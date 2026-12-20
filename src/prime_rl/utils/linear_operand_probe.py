"""Read-only full operands and observed terminal calls for native linear probes."""

import hashlib
import inspect
import json
import os
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import torch
from safetensors.torch import save

from prime_rl.utils.attention_observer import layout, same_bytes, source_pin
from prime_rl.utils.hidden_observer import _snapshot


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def callable_pin(function):
    if inspect.isbuiltin(function):
        import torch._C

        path = Path(torch._C.__file__)
        return {
            "module": function.__module__,
            "qualname": function.__qualname__,
            "extension_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return source_pin(function)


def identity(tensor):
    return (tensor.data_ptr(), tensor.storage_offset(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)


@contextmanager
def observe_terminals(x, weight, bias, *, tgemm=None):
    """Observe actual endpoint calls while invoking every original unchanged."""
    endpoints = [(torch.nn.functional, "linear", "torch.nn.functional.linear")]
    if tgemm is not None:
        endpoints.append((tgemm, "mm", "aiter.tuned_gemm.tgemm.mm"))
    originals, observations = [], []

    def wrapper(original, name):
        @wraps(original)
        def observed(actual_x, actual_weight, actual_bias=None):
            if not observations:
                require(
                    identity(actual_x) == identity(x) and identity(actual_weight) == identity(weight),
                    "Terminal endpoint consumed different input/weight storage or layout",
                )
                require(
                    (actual_bias is None) == (bias is None)
                    and (bias is None or identity(actual_bias) == identity(bias)),
                    "Terminal bias differs",
                )
            entry = {
                "name": name,
                "callable": callable_pin(original),
                "input": layout(actual_x),
                "weight": layout(actual_weight),
                "bias": None if actual_bias is None else layout(actual_bias),
            }
            observations.append(entry)
            result = original(actual_x, actual_weight, actual_bias)
            entry["output"] = layout(result)
            return result

        return observed

    try:
        for owner, attribute, name in endpoints:
            original = getattr(owner, attribute)
            changed = wrapper(original, name)
            originals.append((owner, attribute, original, changed))
            setattr(owner, attribute, changed)
        yield observations
    finally:
        replaced = []
        for owner, attribute, original, changed in reversed(originals):
            if getattr(owner, attribute) is changed:
                setattr(owner, attribute, original)
            else:
                replaced.append(attribute)
        require(not replaced, "Terminal callable changed while being observed: " + str(replaced))


def native_terminal_context():
    """Load the actual optional tgemm endpoint only when its native selector enables it."""
    from vllm import envs
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers import utils

    require(not envs.VLLM_BATCH_INVARIANT, "This probe requires the retained ordinary unquantized dispatch")
    enabled = rocm_aiter_ops.is_tgemm_enabled()
    terminal = None
    if enabled:
        from aiter.tuned_gemm import tgemm

        terminal = tgemm
    endpoints = {"torch.nn.functional.linear": callable_pin(torch.nn.functional.linear)}
    if terminal is not None:
        endpoints["aiter.tuned_gemm.tgemm.mm"] = callable_pin(terminal.mm)
    return terminal, {
        "terminal_endpoints": endpoints,
        "batch_invariant": envs.VLLM_BATCH_INVARIANT,
        "tgemm_enabled": enabled,
        "triton_gemm_enabled": rocm_aiter_ops.is_triton_gemm_enabled(),
        "skinny_enabled": envs.VLLM_ROCM_USE_SKINNY_GEMM,
        "dispatch": source_pin(utils.dispatch_unquantized_gemm()),
        "implementation": source_pin(utils.rocm_unquantized_gemm_impl),
        "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "linear_runtime": linear_runtime_controls(),
    }


def linear_runtime_controls():
    """Observe current linear environment/backend context without changing it."""
    preferred = getattr(torch.backends.cuda, "preferred_blas_library", None)
    environment = {
        name: os.environ.get(name)
        for name in (
            "TORCH_BLAS_PREFER_HIPBLASLT",
            "HIPBLASLT_TUNING_OVERRIDE_FILE",
            "VLLM_BATCH_INVARIANT",
            "VLLM_ROCM_USE_SKINNY_GEMM",
            "VLLM_ROCM_USE_AITER",
            "VLLM_ROCM_USE_AITER_LINEAR",
        )
    }
    tuning = environment["HIPBLASLT_TUNING_OVERRIDE_FILE"]
    return {
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "preferred_blas_backend_supported": preferred is not None,
        "preferred_blas_backend": str(preferred()) if preferred is not None else None,
        "environment": environment,
        "hipblaslt_tuning_sha256": hashlib.sha256(Path(tuning).read_bytes()).hexdigest() if tuning else None,
    }


class LinearOperandObserver:
    """Capture two explicit resident modules in their bound hidden forward context."""

    def __init__(self, modules, hidden, directory, *, terminal_context=native_terminal_context):
        require(set(modules) == {"q_proj", "o_proj"}, "Only block-zero Q and O projections are supported")
        self.hidden, self.directory, self.terminal_context = hidden, Path(directory), terminal_context
        self.directory.mkdir(parents=True, exist_ok=False)
        self.restore, self.records, self.weights = [], [], {}
        try:
            for name, module in modules.items():
                method = module.quant_method
                require("apply" not in vars(method), "Refuse an existing linear apply wrapper")
                original = method.apply
                changed = self._wrap(name, module, original)
                method.apply = changed
                self.restore.append((method, changed))
        except BaseException:
            self.close()
            raise

    def _wrap(self, name, module, original):
        @wraps(original)
        def observed(layer, x, bias=None):
            require(
                layer is module and self.hidden.active is not None and self.hidden.active_context is not None,
                "Linear operand capture lacks a native forward context",
            )
            require(
                x.ndim == 3 and x.shape[0] == 1 and x.shape[-1] == 4096 and module.weight.shape == (4096, 4096),
                "Require retained block-zero Q/O full prefill dimensions",
            )
            ids = self.hidden.active["input_ids"].reshape(-1)
            positions = self.hidden.active["positions"].reshape(-1)
            require(x.shape[1] == ids.numel(), "Linear input rows differ from active native IDs")
            context = dict(self.hidden.active_context)
            sequence = len(self.records) + 1
            stem = f"operand-{sequence:06d}-{name}"
            tensors = {
                "input": _snapshot(x),
                "weight": _snapshot(module.weight),
                "input_ids": _snapshot(ids),
                "positions": _snapshot(positions),
            }
            if bias is not None:
                tensors["bias"] = _snapshot(bias)
            before = {
                "input": layout(x),
                "weight": layout(module.weight),
                "bias": None if bias is None else layout(bias),
            }
            tgemm, selectors = self.terminal_context()
            with observe_terminals(x, module.weight, bias, tgemm=tgemm) as calls:
                output = original(layer, x, bias)
            require(
                calls and all("output" in call for call in calls),
                "No completed actual linear terminal call was observed",
            )
            require(
                len(calls) <= 2 and len({call["name"] for call in calls}) == len(calls),
                "Unexpected repeated terminal calls",
            )
            require(
                calls[0]["output"]["shape"] == list(output.shape) and calls[0]["output"]["dtype"] == str(output.dtype),
                "Apply output differs from observed terminal output",
            )
            require(dict(self.hidden.active_context) == context, "Linear native forward context changed")
            _, after_selectors = self.terminal_context()
            require(selectors == after_selectors, "Native linear selectors changed")
            require(
                same_bytes(tensors["input"], _snapshot(x)) and same_bytes(tensors["weight"], _snapshot(module.weight)),
                "Native linear input or weight mutated",
            )
            require(bias is None or same_bytes(tensors["bias"], _snapshot(bias)), "Native linear bias mutated")
            require(
                before
                == {
                    "input": layout(x),
                    "weight": layout(module.weight),
                    "bias": None if bias is None else layout(bias),
                },
                "Native linear operand layout changed",
            )
            tensors["output"] = _snapshot(output)
            resident = {key: tensors.pop(key) for key in ("weight", "bias") if key in tensors}
            if name not in self.weights:
                weight_raw = save(resident)
                weight_file = f"resident-{name}.safetensors"
                with (self.directory / weight_file).open("xb") as stream:
                    stream.write(weight_raw)
                self.weights[name] = (resident, weight_file, hashlib.sha256(weight_raw).hexdigest())
            previous, weight_file, weight_sha = self.weights[name]
            require(
                set(previous) == set(resident) and all(same_bytes(previous[key], resident[key]) for key in resident),
                "Resident projection weights changed within one captured generation",
            )
            raw = save(tensors)
            with (self.directory / (stem + ".safetensors")).open("xb") as stream:
                stream.write(raw)
            record = {
                "schema_version": 1,
                "kind": "native_linear_operand_capture",
                "qualification": False,
                "projection": name,
                "sequence": sequence,
                "identity": self.hidden.identity,
                "forward_context": context,
                "source_layout": {**before, "output": layout(output)},
                "module_class": type(module).__module__ + "." + type(module).__qualname__,
                "apply_source": source_pin(original),
                "observer_source": source_pin(type(self)),
                "terminal_calls": calls,
                "selectors": selectors,
                "resident_file": weight_file,
                "resident_sha256": weight_sha,
                "tensor_file": stem + ".safetensors",
                "tensor_sha256": hashlib.sha256(raw).hexdigest(),
                "scope": "Actual full operands/output; endpoint observation does not identify a HIP BLAS algorithm.",
            }
            write(self.directory / (stem + ".json"), record)
            self.records.append(record)
            return output

        return observed

    def close(self):
        replaced = 0
        for method, changed in reversed(self.restore):
            if method.apply is changed:
                del method.apply
            else:
                replaced += 1
        self.restore.clear()
        require(not replaced, "Cannot restore a replaced linear apply wrapper")
        return {
            "closed": True,
            "records": len(self.records),
            "record_files": [f"operand-{row['sequence']:06d}-{row['projection']}.json" for row in self.records],
        }


@contextmanager
def bf16_reduction_diagnostic(disable):
    """Restore the one optional replay-only flag even when the operator fails."""
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        if disable:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        yield {
            "diagnostic_intervention": disable,
            "before": previous,
            "during": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        }
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous
