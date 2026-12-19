"""Opt-in unfused HF Qwen3 operations inside vLLM's Transformers backend."""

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
        if torch.get_float32_matmul_precision() != "highest" or os.environ.get("TRITON_F32_DEFAULT") != "ieee":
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
