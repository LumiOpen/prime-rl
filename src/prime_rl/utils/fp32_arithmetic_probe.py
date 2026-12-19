"""In-worker FP32 arithmetic checks against deterministic FP64 references.

The GPU entrypoint uses the worker's actual frozen TritonAttentionImpl.forward.
CPU helpers establish reference and TF32-control sensitivity only.
"""

import hashlib
import inspect
import json
import math
import os
from pathlib import Path

import torch

POLICY = "fp32-adversarial-arithmetic-v2"
ABSOLUTE_ERROR_LIMIT = 32 * 2**-23
MIN_CONTROL_ERROR = 64 * ABSOLUTE_ERROR_LIMIT
FROZEN_SOURCES = {
    "backend": "20b4dd5f8c15cd2d6f9598268368f5fc572f2c980eb75327c5992100c49ff3ed",
    "kernel": "992a2bc892e2e2b43fbd3c8163816ccf7e97ced56cb542bd827adb0ddb2df9fa",
    "softmax_helpers": "8c730611e7b3c5fb7579ec7846d56a2ab7e348ce06b39136da22072ecc363c95",
    "linear": "10b1ebae493158ca1074aef37a9f466f4e8e536c5a71d91c5b66062095ce3a44",
    "linear_utils": "8d732d33cbc9ebcf18eba9ec3ef3ecedd46d0fc1405beff97d2854fadb7532fd",
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def round_tf32(value):
    """Round finite FP32 operands to a 10-bit mantissa, nearest-even."""
    need(value.dtype == torch.float32 and torch.isfinite(value).all().item(), "TF32 control needs finite FP32 input")
    bits = value.contiguous().view(torch.int32)
    return ((bits + 0xFFF + ((bits >> 13) & 1)) & -8192).view(torch.float32)


def gemm_inputs():
    left = torch.ones(64, 1024, dtype=torch.float32)
    left[:, ::2] += 2**-12
    left[1::2] *= -1
    right = torch.ones(1024, 64, dtype=torch.float32)
    right[1::2] = -1
    right[:, 1::2] *= -1
    return left, right


def decode_linear_inputs(rows):
    """Use the same adversarial operand construction at decode-sized M."""
    need(type(rows) is int and rows in (1, 4), "Decode linear screen supports M=1 or M=4")
    left, right = gemm_inputs()
    return left[:rows].contiguous(), right.T.contiguous()


def attention_inputs(head_size, num_heads, num_kv_heads, case):
    need(type(head_size) is int and head_size >= 16 and head_size % 2 == 0, "Use an even head size of at least 16")
    need(
        type(num_heads) is int
        and type(num_kv_heads) is int
        and num_kv_heads > 0
        and num_heads >= num_kv_heads
        and num_heads % num_kv_heads == 0,
        "Invalid grouped attention heads",
    )
    need(case in {"qk_resolution", "pv_resolution"}, "Unknown arithmetic attention case")
    q = torch.zeros(4, num_heads, head_size, dtype=torch.float32)
    k = torch.zeros(4, num_kv_heads, head_size, dtype=torch.float32)
    v = torch.ones(4, num_kv_heads, head_size, dtype=torch.float32)
    v[1::2] = -1
    if case == "qk_resolution":
        q.fill_(1)
        q[:, :, ::2] += 2**-12
        k.fill_(1)
        k[:, :, 1::2] = -1
        k[1::2] *= -1
    else:
        v[::2] += 2**-12
    return q, k, v


def attention_reference(q, k, v, scale, *, reduced_stage=None):
    """Causal prefill reference; controls quantize only the named GEMM operands."""
    need(reduced_stage in {None, "qk", "pv"}, "Unknown reduced-precision control")
    if reduced_stage == "qk":
        q, k = round_tf32(q), round_tf32(k)
    repeat = q.shape[1] // k.shape[1]
    query = q.double().transpose(0, 1)
    key = k.double().repeat_interleave(repeat, dim=1).transpose(0, 1)
    value = v.double().repeat_interleave(repeat, dim=1).transpose(0, 1)
    scores = (query @ key.transpose(-2, -1)) * scale
    causal = torch.ones(q.shape[0], k.shape[0], dtype=torch.bool, device=q.device).triu(1)
    scores.masked_fill_(causal, -math.inf)
    if reduced_stage == "pv":
        exponent = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
        normalizer = exponent.sum(dim=-1, keepdim=True)
        exponent = round_tf32(exponent.float()).double()
        value = round_tf32(value.float()).double()
        result = (exponent @ value) / normalizer
    else:
        result = torch.softmax(scores, dim=-1) @ value
    return result.transpose(0, 1).contiguous()


def assess(actual, reference, control):
    need(actual.shape == reference.shape == control.shape, "Arithmetic output shapes differ")
    need(reference.dtype == torch.float64 and torch.isfinite(reference).all().item(), "Reference must be finite FP64")
    need(torch.isfinite(control).all().item(), "Reduced-precision control must be finite")
    finite = torch.isfinite(actual).all().item()
    error = (actual.double() - reference).abs().max().item() if finite else None
    control_error = (control.double() - reference).abs().max().item()
    return {
        "passed": finite and error <= ABSOLUTE_ERROR_LIMIT and control_error >= MIN_CONTROL_ERROR,
        "finite": finite,
        "max_absolute_error": error,
        "absolute_error_limit": ABSOLUTE_ERROR_LIMIT,
        "control_max_absolute_error": control_error,
        "minimum_control_error": MIN_CONTROL_ERROR,
    }


def _source(module):
    path = Path(inspect.getfile(module))
    with path.open("rb") as stream:
        return {"path": str(path), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def _metadata(module, query, key):
    device = query.device
    return module.TritonAttentionMetadata(
        num_actual_tokens=query.shape[0],
        max_query_len=query.shape[0],
        query_start_loc=torch.tensor([0, query.shape[0]], dtype=torch.int32, device=device),
        max_seq_len=key.shape[0],
        seq_lens=torch.tensor([key.shape[0]], dtype=torch.int32, device=device),
        block_table=torch.tensor([[0]], dtype=torch.int32, device=device),
        slot_mapping=torch.arange(key.shape[0], dtype=torch.int64, device=device),
        seq_threshold_3D=0,
        num_par_softmax_segments=0,
        softmax_segm_output=None,
        softmax_segm_max=None,
        softmax_segm_expsum=None,
        causal=True,
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
    )


def run_fp32_arithmetic_probe(attention_layer, output_directory, *, linear_layer=None):
    """Call inside the FP32 worker on an actual layer; never changes math policy."""
    need(torch.cuda.is_available() and torch.version.hip is not None, "Actual ROCm GPU worker required")
    need(
        torch.get_float32_matmul_precision() == "highest" and not torch.backends.cuda.matmul.allow_tf32,
        "Worker must already select highest FP32 matmul without TF32",
    )
    need(os.environ.get("TRITON_F32_DEFAULT") == "ieee", "Worker must already select IEEE Triton arithmetic")
    import triton
    import triton._C.libtriton as native_compiler
    import triton.backends.amd.compiler as compiler
    from safetensors.torch import save_file
    from vllm.model_executor.layers import linear
    from vllm.model_executor.layers import utils as linear_utils
    from vllm.v1.attention.backends import triton_attn
    from vllm.v1.attention.ops import triton_attention_helpers, triton_unified_attention

    impl = attention_layer.impl
    need(
        type(impl) is triton_attn.TritonAttentionImpl,
        "Probe requires the worker's native Triton attention implementation",
    )
    need(
        getattr(impl.forward, "__func__", None) is triton_attn.TritonAttentionImpl.forward,
        "Native attention method has been replaced",
    )
    need(
        impl.attn_type == triton_attn.AttentionType.DECODER
        and impl.kv_cache_dtype == "auto"
        and impl.alibi_slopes is None
        and impl.sliding_window == (-1, -1)
        and impl.logits_soft_cap == 0
        and impl.sinks is None
        and impl.chunk_lookback == -1
        and not impl.use_td,
        "Arithmetic probe supports plain unquantized causal Triton attention only",
    )
    sources = {
        "backend": _source(triton_attn),
        "kernel": _source(triton_unified_attention),
        "compiler": _source(compiler),
        "native_compiler": _source(native_compiler),
        "softmax_helpers": _source(triton_attention_helpers),
        "linear": _source(linear),
        "linear_utils": _source(linear_utils),
    }
    need(
        all(sources[name]["sha256"] == pin for name, pin in FROZEN_SOURCES.items()),
        "Arithmetic probe API differs from the reviewed frozen Triton attention source",
    )
    need(
        triton_attn.unified_attention is triton_unified_attention.unified_attention,
        "Native attention dispatch has an unexpected wrapper",
    )
    device = attention_layer._k_scale.device
    need(device.type == "cuda", "Actual worker attention layer must reside on the GPU")
    need(
        linear_layer is not None
        and type(linear_layer.quant_method) is linear.UnquantizedLinearMethod
        and getattr(linear_layer.quant_method.apply, "__func__", None) is linear.UnquantizedLinearMethod.apply
        and linear_layer.weight.dtype == torch.float32
        and linear_layer.weight.device == device,
        "Decode arithmetic screen requires the live worker's native FP32 unquantized linear method",
    )
    need(
        linear.dispatch_unquantized_gemm is linear_utils.dispatch_unquantized_gemm
        and linear.dispatch_unquantized_gemm() is linear_utils.rocm_unquantized_gemm,
        "Decode linear dispatch differs from the frozen ROCm implementation",
    )
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "status": "started",
        "gpu_executed": False,
        "policy": POLICY,
        "torch_version": str(torch.__version__),
        "hip_version": torch.version.hip,
        "triton_version": triton.__version__,
        "sources": sources,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"),
        "cases": {},
        "scope": "Synthetic IEEE-sensitive GEMM and frozen native causal attention arithmetic; not full-model parity or qualification.",
        "model_parity_qualified": False,
    }
    tensors = {}
    try:
        with torch.no_grad():
            left, right = gemm_inputs()
            reference = left.double() @ right.double()
            control = round_tf32(left).double() @ round_tf32(right).double()
            actual = (left.to(device) @ right.to(device)).cpu()
            report["gpu_executed"] = True
            need(actual.dtype == torch.float32, "Worker GEMM did not produce FP32 output")
            report["cases"]["gemm"] = assess(actual, reference, control)
            tensors.update(
                {
                    "gemm.left": left,
                    "gemm.right": right,
                    "gemm.reference": reference,
                    "gemm.control": control,
                    "gemm.actual": actual,
                }
            )
            for rows in (1, 4):
                case = f"native_linear_m{rows}"
                inputs, weight = decode_linear_inputs(rows)
                reference = inputs.double() @ weight.double().T
                control = round_tf32(inputs).double() @ round_tf32(weight).double().T
                private = torch.nn.Module()
                private.register_parameter("weight", torch.nn.Parameter(weight.to(device), requires_grad=False))
                calls = []
                dispatch = linear.dispatch_unquantized_gemm

                def witnessed_linear_dispatch():
                    selected = dispatch()
                    need(selected is linear_utils.rocm_unquantized_gemm, "Live linear selected a different kernel path")
                    calls.append(selected.__module__ + "." + selected.__qualname__)
                    return selected

                linear.dispatch_unquantized_gemm = witnessed_linear_dispatch
                try:
                    actual = linear_layer.quant_method.apply(private, inputs.to(device), bias=None)
                finally:
                    need(
                        linear.dispatch_unquantized_gemm is witnessed_linear_dispatch, "Linear dispatch witness changed"
                    )
                    linear.dispatch_unquantized_gemm = dispatch
                torch.cuda.synchronize(device)
                need(
                    actual.dtype == torch.float32 and len(calls) == 1, "Native linear did not execute one FP32 dispatch"
                )
                actual = actual.cpu()
                report["cases"][case] = {
                    **assess(actual, reference, control),
                    "m": rows,
                    "n": weight.shape[0],
                    "k": weight.shape[1],
                    "live_layer_class": type(linear_layer).__module__ + "." + type(linear_layer).__qualname__,
                    "method_class": type(linear_layer.quant_method).__module__
                    + "."
                    + type(linear_layer.quant_method).__qualname__,
                    "native_dispatch_calls": calls,
                    "weight_scope": "private synthetic weights; live model weights are unchanged",
                }
                tensors.update(
                    {
                        f"{case}.{key}": tensor
                        for key, tensor in (
                            ("inputs", inputs),
                            ("weight", weight),
                            ("reference", reference),
                            ("control", control),
                            ("actual", actual),
                        )
                    }
                )
            for case, stage in (("qk_resolution", "qk"), ("pv_resolution", "pv")):
                q, k, v = attention_inputs(impl.head_size, impl.num_heads, impl.num_kv_heads, case)
                reference = attention_reference(q, k, v, impl.scale)
                control = attention_reference(q, k, v, impl.scale, reduced_stage=stage)
                query, key, value = (tensor.to(device) for tensor in (q, k, v))
                cache = torch.zeros(1, impl.num_kv_heads, 16, 2 * impl.head_size, dtype=torch.float32, device=device)
                cache[0, :, : key.shape[0], : impl.head_size] = key.transpose(0, 1)
                cache[0, :, : value.shape[0], impl.head_size :] = value.transpose(0, 1)
                output = torch.full_like(query, math.nan)
                metadata = _metadata(triton_attn, query, key)
                calls = []
                native = triton_attn.unified_attention

                def witnessed(*args, **kwargs):
                    calls.append(1)
                    return native(*args, **kwargs)

                triton_attn.unified_attention = witnessed
                try:
                    returned = impl.forward(attention_layer, query, key, value, cache, metadata, output)
                finally:
                    need(triton_attn.unified_attention is witnessed, "Another owner changed the probe dispatch witness")
                    triton_attn.unified_attention = native
                torch.cuda.synchronize(device)
                need(
                    returned is output and len(calls) == 1,
                    "Native forward did not execute exactly one unified attention call",
                )
                actual = output.cpu()
                report["cases"][case] = {
                    **assess(actual, reference, control),
                    "native_dispatch_calls": len(calls),
                    "num_heads": impl.num_heads,
                    "num_kv_heads": impl.num_kv_heads,
                    "head_size": impl.head_size,
                    "scale": impl.scale,
                }
                tensors.update(
                    {
                        f"{case}.{name}": tensor
                        for name, tensor in (
                            ("q", q),
                            ("k", k),
                            ("v", v),
                            ("reference", reference),
                            ("control", control),
                            ("actual", actual),
                        )
                    }
                )
        report["status"] = "passed" if all(case["passed"] for case in report["cases"].values()) else "failed"
    except Exception as error:
        report.update(status="error", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save_file(tensors, directory / "tensors.safetensors")
        report["tensors_sha256"] = hashlib.sha256((directory / "tensors.safetensors").read_bytes()).hexdigest()
        (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    need(
        report["status"] == "passed",
        "Insufficient arithmetic evidence under the declared screen; retain probe evidence",
    )
    return report
