"""Opt-in unfused HF Qwen3 operations inside vLLM's Transformers backend."""

import hashlib
import inspect
import logging
import os
from contextvars import ContextVar
from pathlib import Path

import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3DecoderLayer, Qwen3MLP, Qwen3RMSNorm

_PRISTINE_FORWARDS = {
    cls: (cls.forward, cls.forward.__code__) for cls in (Qwen3RMSNorm, Qwen3MLP, Qwen3Attention, Qwen3DecoderLayer)
}


def fp32_runtime_policy():
    """Inspect effective math controls without changing process-wide precision."""
    validate_hf_kernel_policy()
    policy = {
        "matmul_precision": torch.get_float32_matmul_precision(),
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "use_hub_kernels": os.environ.get("USE_HUB_KERNELS"),
        "hipblaslt_allow_tf32": os.environ.get("HIPBLASLT_ALLOW_TF32"),
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "fp32_precision": getattr(torch.backends.cuda.matmul, "fp32_precision", "ieee"),
        "parent_fp32_precision": getattr(torch.backends, "fp32_precision", "ieee"),
        "cuda_fp32_precision": getattr(torch.backends.cuda, "fp32_precision", "none"),
    }
    if policy["matmul_precision"] != "highest" or policy["allow_tf32"]:
        raise ValueError("FP32 compute requires effective highest PyTorch matmul precision without TF32")
    if policy["fp32_precision"] not in ("ieee", "none") or (
        policy["fp32_precision"] == "none"
        and any(policy[name] not in ("ieee", "none") for name in ("parent_fp32_precision", "cuda_fp32_precision"))
    ):
        raise ValueError("FP32 compute requires IEEE backend precision")
    if any(policy[name] not in (None, "0") for name in ("hipblaslt_allow_tf32", "nvidia_tf32_override")):
        raise ValueError("FP32 compute rejects TF32 environment overrides")
    return policy


def validate_fp32_forward(model, position_ids, mm_kwargs=None):
    if not hasattr(model, "_prime_fp32_runtime"):
        return False
    if model.config.use_cache or mm_kwargs:
        raise ValueError("FP32 eager training requires cache-free text packing without an attention-mask override")
    if torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"):
        raise ValueError("FP32 compute does not support autocast")
    from prime_rl.utils.sequence import validate_eager_packed_positions

    fp32_runtime_policy()
    validate_eager_packed_positions(position_ids)
    return True


def fp32_trainer_runtime(model):
    """Inspect the actual tree, including native FSDP/checkpoint wrappers."""
    from torch.distributed.fsdp import FSDPModule

    if model.config._attn_implementation != "eager":
        raise ValueError("FP32 trainer requires actual eager attention")
    if any(value.dtype != torch.float32 for value in model.parameters()) or any(
        value.dtype != torch.float32 for value in model.buffers() if value.is_floating_point()
    ):
        raise ValueError("FP32 trainer found non-FP32 parameters or floating buffers")
    policies = {}
    for name, module in model.named_modules():
        if isinstance(module, FSDPModule):
            policy = module._get_fsdp_state()._mp_policy
            if (
                policy.param_dtype != torch.float32
                or policy.reduce_dtype != torch.float32
                or policy.output_dtype not in (None, torch.float32)
            ):
                raise ValueError("FP32 trainer FSDP compute/output dtype differs")
            policies[name] = {
                "param_dtype": str(policy.param_dtype),
                "reduce_dtype": str(policy.reduce_dtype),
                "output_dtype": str(policy.output_dtype),
            }
    classes = (Qwen3Attention, Qwen3DecoderLayer, Qwen3MLP, Qwen3RMSNorm)
    modules = {name: module for name, module in model.named_modules() if isinstance(module, classes)}
    if any("forward" in module.__dict__ for module in modules.values()):
        raise ValueError("FP32 trainer has an instance-level HF forward override")
    count = model.config.num_hidden_layers
    expected = (count, count, count, 4 * count + 1)
    if tuple(sum(isinstance(module, cls) for module in modules.values()) for cls in classes) != expected:
        raise ValueError("FP32 trainer no longer contains the expected HF Qwen3 operations")
    for cls, (original, code) in _PRISTINE_FORWARDS.items():
        if cls.forward is not original or cls.forward.__code__ is not code:
            raise ValueError("FP32 trainer HF class forward was replaced")
    if any(
        module.variance_epsilon != model.config.rms_norm_eps
        for module in modules.values()
        if isinstance(module, Qwen3RMSNorm)
    ):
        raise ValueError("FP32 trainer RMSNorm epsilon differs from model config")
    return {
        "precision": fp32_runtime_policy(),
        "modules": {
            name: type(module).__module__ + "." + type(module).__qualname__ for name, module in modules.items()
        },
        "rms_norm_eps": model.config.rms_norm_eps,
        "fsdp_policies": policies,
    }


def fp32_sampler_runtime(worker):
    """Inspect the loaded worker, shared by the probe and native load capture."""
    config, model = worker.vllm_config, worker.model_runner.model
    if torch.version.hip is None or config.model_config.dtype != torch.float32:
        raise ValueError("The FP32 sampler reference requires ROCm and FP32 model dtype")
    import triton.backends.amd.compiler
    import triton.language.core
    from vllm import envs
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers import linear, vocab_parallel_embedding
    from vllm.model_executor.layers import utils as linear_utils
    from vllm.v1.attention.backends import triton_attn
    from vllm.v1.attention.ops import triton_unified_attention

    validate_transformers_qwen3(config)
    if not (config.additional_config or {}).get("preserve_hf_qwen3_ops", False):
        raise ValueError("FP32 sampler requires preserved HF operations")
    if config.cache_config.cache_dtype != "auto":
        raise ValueError("FP32 sampler requires unquantized auto KV cache")
    if envs.VLLM_BATCH_INVARIANT or rocm_aiter_ops.is_tgemm_enabled():
        raise ValueError("FP32 sampler requires ordinary ROCm GEMM without AITER tuned or batch-invariant GEMM")
    if linear_utils.dispatch_unquantized_gemm() is not linear_utils.rocm_unquantized_gemm:
        raise ValueError("FP32 sampler linear dispatch differs from the ROCm reference")
    methods = {}
    for name, module in model.named_modules():
        expected = (
            linear.UnquantizedLinearMethod
            if isinstance(module, linear.LinearBase)
            else (
                vocab_parallel_embedding.UnquantizedEmbeddingMethod
                if isinstance(module, vocab_parallel_embedding.VocabParallelEmbedding)
                else None
            )
        )
        if expected is not None:
            if type(module.quant_method) is not expected:
                raise ValueError("FP32 sampler has a nonstandard linear method")
            methods[name] = type(module.quant_method).__module__ + "." + type(module.quant_method).__qualname__
    if any(value.dtype != torch.float32 for value in model.parameters()) or any(
        value.dtype != torch.float32 for value in model.buffers() if value.is_floating_point()
    ):
        raise ValueError("FP32 sampler found non-FP32 parameters or floating buffers")
    if set(model.attention_instances) != set(range(model.text_config.num_hidden_layers)) or any(
        type(paged.impl) is not triton_attn.TritonAttentionImpl
        or getattr(paged.impl.forward, "__func__", None) is not triton_attn.TritonAttentionImpl.forward
        or paged.impl.attn_type != triton_attn.AttentionType.DECODER
        for paged in model.attention_instances.values()
    ):
        raise ValueError("FP32 sampler did not select native Triton attention on every layer")
    if triton_attn.unified_attention is not triton_unified_attention.unified_attention:
        raise ValueError("FP32 sampler unified attention dispatch was replaced")
    return {
        "precision": fp32_runtime_policy(),
        "hf_modules": inspect_hf_qwen3_modules(model.model, model.text_config.num_hidden_layers),
        "rms_norm_eps": model.text_config.rms_norm_eps,
        "triton_f32_default": os.environ.get("TRITON_F32_DEFAULT"),
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"),
        "kv_cache_dtype": config.cache_config.cache_dtype,
        "attention_dispatch": "TritonAttentionImpl.forward -> unified_attention (decoder)",
        "linear_dispatch": {
            "function": linear_utils.rocm_unquantized_gemm.__module__
            + "."
            + linear_utils.rocm_unquantized_gemm.__qualname__,
            "methods": methods,
            "source_sha256": hashlib.sha256(Path(inspect.getfile(linear_utils)).read_bytes()).hexdigest(),
            "skinny_enabled": envs.VLLM_ROCM_USE_SKINNY_GEMM,
            "aiter_triton_gemm_enabled": rocm_aiter_ops.is_triton_gemm_enabled(),
            "fp32_path": "The pinned ROCm implementation dtype-gates skinny/AITER Triton GEMM to FP16/BF16; FP32 uses torch.nn.functional.linear",
        },
        "attention_source": {
            name: hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest()
            for name, module in (
                ("amd.compiler", triton.backends.amd.compiler),
                ("language.core", triton.language.core),
                ("vllm.triton_attn", triton_attn),
                ("vllm.triton_unified_attention", triton_unified_attention),
            )
        },
    }


def validate_transformers_qwen3(config):
    model = config.model_config
    if model.model_impl != "transformers" or model.hf_config.model_type != "qwen3":
        raise ValueError("Preserving HF operations requires the Transformers backend and dense Qwen3")
    if model.hf_config.architectures != ["Qwen3ForCausalLM"]:
        raise ValueError("Preserving HF operations supports only Qwen3ForCausalLM")
    if (
        model.dtype not in (torch.bfloat16, torch.float32)
        or not model.enforce_eager
        or config.compilation_config.mode != 0
    ):
        raise ValueError("Preserving HF operations requires eager BF16/FP32 with compilation mode NONE")
    if model.dtype == torch.float32:
        fp32_runtime_policy()
        if os.environ.get("TRITON_F32_DEFAULT") != "ieee":
            raise ValueError(
                "FP32 preserved HF operations require highest PyTorch matmul precision and TRITON_F32_DEFAULT=ieee"
            )
        if (config.additional_config or {}).get("fp32_lm_head", False):
            raise ValueError("FP32 models use the native FP32 head; set enable_fp32_lm_head=false")
    if config.load_config.load_format not in ("auto", "safetensors", "pt", "dummy"):
        raise ValueError("Preserving HF operations requires a standard or dummy model loader")
    if model.quantization is not None or config.quant_config is not None:
        raise ValueError("Preserving HF operations does not support quantization")
    if config.lora_config is not None or config.speculative_config is not None:
        raise ValueError("Preserving HF operations does not support LoRA or speculative decoding")
    if config.parallel_config.pipeline_parallel_size != 1:
        raise ValueError("Preserving HF operations requires pipeline_parallel_size=1")
    if config.parallel_config.data_parallel_size != 1:
        raise ValueError("Preserving HF operations requires data_parallel_size=1")
    tp = config.parallel_config.tensor_parallel_size
    if tp < 1 or model.hf_config.num_attention_heads % tp or model.hf_config.num_key_value_heads % tp:
        raise ValueError("Preserving HF operations requires TP to divide both query and KV head counts")
    if (config.additional_config or {}).get("hf_qwen3_rms_norm", False):
        raise ValueError("Use preserved HF operations without the separate native RMSNorm arithmetic patch")
    validate_hf_kernel_policy()


def validate_hf_kernel_policy():
    from transformers.integrations import hub_kernels

    if os.environ.get("USE_HUB_KERNELS", "").upper() != "NO":
        raise ValueError("Preserving HF operations requires USE_HUB_KERNELS=NO before importing Transformers")
    enabled = hub_kernels._kernels_enabled
    kernels_enabled = enabled() if callable(enabled) else enabled
    if kernels_enabled:
        raise ValueError("HF hub kernels were enabled at import; restart with USE_HUB_KERNELS=NO")


def inspect_hf_qwen3_modules(model, num_layers):
    """Require actual HF operation classes before and after parallel rewiring."""
    from transformers.activations import ACT2FN
    from transformers.models.qwen3 import modeling_qwen3
    from transformers.models.qwen3.modeling_qwen3 import (
        Qwen3Attention,
        Qwen3MLP,
        Qwen3Model,
        Qwen3RMSNorm,
        Qwen3RotaryEmbedding,
    )

    validate_hf_kernel_policy()
    for cls, (original, code) in _PRISTINE_FORWARDS.items():
        if cls.forward is not original or cls.forward.__code__ is not code:
            raise ValueError(f"HF operation forward was replaced at class level: {cls.__name__}")
    if type(model) is not Qwen3Model:
        raise ValueError("Preserving HF operations requires an actual HF Qwen3Model")
    expected = {"norm": Qwen3RMSNorm, "rotary_emb": Qwen3RotaryEmbedding}
    for index in range(num_layers):
        prefix = f"layers.{index}"
        expected.update(
            {
                prefix: Qwen3DecoderLayer,
                f"{prefix}.input_layernorm": Qwen3RMSNorm,
                f"{prefix}.post_attention_layernorm": Qwen3RMSNorm,
                f"{prefix}.self_attn": Qwen3Attention,
                f"{prefix}.self_attn.q_norm": Qwen3RMSNorm,
                f"{prefix}.self_attn.k_norm": Qwen3RMSNorm,
                f"{prefix}.mlp": Qwen3MLP,
            }
        )
    actual = dict(model.named_modules())
    for name, expected_type in expected.items():
        if name not in actual or type(actual[name]) is not expected_type:
            raise ValueError(f"HF operation was replaced or is missing: {name}")
        if expected_type in (Qwen3RMSNorm, Qwen3MLP, Qwen3Attention, Qwen3DecoderLayer):
            forward = actual[name].forward
            # Newer HF releases wrap attention for keyword deprecation. Norm
            # and GLU forwards must remain direct, without kernel wrappers.
            source_forward = (
                inspect.unwrap(forward) if expected_type in (Qwen3Attention, Qwen3DecoderLayer) else forward
            )
            if (
                getattr(forward, "__func__", None) is not expected_type.forward
                or Path(inspect.getfile(source_forward)).resolve() != Path(modeling_qwen3.__file__).resolve()
            ):
                raise ValueError(f"HF operation forward was replaced: {name}")
    if model.config.hidden_act != "silu" or any(
        type(layer.mlp.act_fn) is not type(ACT2FN["silu"]) for layer in model.layers
    ):
        raise ValueError("Preserving HF operations requires the original HF SiLU activation")
    return {name: type(actual[name]).__module__ + "." + type(actual[name]).__qualname__ for name in expected}


def monkey_patch_hf_qwen3_transformers_ops():
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader
    from vllm.model_executor.models.transformers.base import Base
    from vllm.model_executor.models.transformers.fuser import Fusers

    if getattr(Fusers.__init__, "_prime_preserve_hf_qwen3", False):
        return
    original_init = Fusers.__init__
    original_replace = Base.recursive_replace
    original_load = BaseModelLoader.load_model
    loading_config = ContextVar("prime_preserve_hf_qwen3_config", default=None)

    def patched_init(self, model, model_config):
        config = loading_config.get()
        if config is None:
            return original_init(self, model, model_config)
        validate_transformers_qwen3(config)
        inspect_hf_qwen3_modules(model, model_config.hf_config.num_hidden_layers)
        # Empty fuser registry bypasses norm/GLU/QKV graph rewrites. Base still
        # replaces individual linear layers using the HF tensor-parallel plan.
        self.model_config = model_config
        self.data = {}

    def patched_replace(self):
        config = loading_config.get()
        enabled = config is not None
        if enabled:
            validate_transformers_qwen3(config)
        original_replace(self)
        if enabled:
            classes = inspect_hf_qwen3_modules(self.model, self.text_config.num_hidden_layers)
            self._prime_preserved_hf_qwen3_modules = classes
            logging.getLogger(__name__).warning(
                "Preserved %d HF Qwen3 operations; vLLM attention and parallel linears remain active", len(classes)
            )

    patched_init._prime_preserve_hf_qwen3 = True
    Fusers.__init__ = patched_init
    Base.recursive_replace = patched_replace

    def patched_load(self, vllm_config, model_config, prefix=""):
        enabled = (vllm_config.additional_config or {}).get("preserve_hf_qwen3_ops", False)
        if enabled:
            validate_transformers_qwen3(vllm_config)
        token = loading_config.set(vllm_config if enabled else None)
        try:
            model = original_load(self, vllm_config, model_config, prefix)
        finally:
            loading_config.reset(token)
        if enabled and not getattr(model, "_prime_preserved_hf_qwen3_modules", None):
            raise ValueError("HF operations were requested but the Transformers backend did not verify them")
        if (
            enabled
            and inspect_hf_qwen3_modules(model.model, model.text_config.num_hidden_layers)
            != model._prime_preserved_hf_qwen3_modules
        ):
            raise ValueError("HF operations changed during model loading")
        return model

    BaseModelLoader.load_model = patched_load
