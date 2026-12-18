"""Opt-in, eager Qwen3 norm arithmetic for trainer/sampler parity experiments."""

import logging
import math
from types import MethodType

import torch


def hf_qwen3_rms_norm(x, weight, epsilon, residual=None):
    """Match HF Qwen3's cast-before-gamma norm, retaining BF16 residual addition."""
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("HF Qwen3 RMSNorm requires BF16 inputs and weights")
    if x.ndim < 2 or weight.shape != (x.shape[-1],) or weight.device != x.device:
        raise ValueError("HF Qwen3 RMSNorm requires [..., hidden] inputs and [hidden] weights on one device")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("HF Qwen3 RMSNorm requires a finite positive epsilon")
    if residual is not None:
        if residual.dtype != x.dtype or residual.shape != x.shape or residual.device != x.device:
            raise ValueError("HF Qwen3 RMSNorm residual must match input shape, dtype and device")
        x = x + residual
        residual = x
    hidden = x.to(torch.float32)
    variance = hidden.pow(2).mean(-1, keepdim=True)
    hidden = hidden * torch.rsqrt(variance + epsilon)
    output = weight * hidden.to(x.dtype)
    return output if residual is None else (output, residual)


def validate_hf_qwen3_norm_config(vllm_config):
    """Fail closed for configurations outside this narrowly scoped experiment."""
    model = vllm_config.model_config
    hf = model.hf_config
    if hf.model_type != "qwen3" or hf.architectures != ["Qwen3ForCausalLM"]:
        raise ValueError("HF Qwen3 RMSNorm supports only dense Qwen3ForCausalLM")
    if model.dtype != torch.bfloat16 or not model.enforce_eager:
        raise ValueError("HF Qwen3 RMSNorm requires BF16 and enforce_eager=true")
    if vllm_config.compilation_config.mode != 0:
        raise ValueError("HF Qwen3 RMSNorm requires compilation_config.mode=0 (NONE)")
    if vllm_config.load_config.load_format not in ("auto", "safetensors", "pt", "dummy"):
        raise ValueError("HF Qwen3 RMSNorm requires a standard or dummy model loader")
    if vllm_config.quant_config is not None or model.quantization is not None:
        raise ValueError("HF Qwen3 RMSNorm does not support quantized models")
    if vllm_config.lora_config is not None or vllm_config.speculative_config is not None:
        raise ValueError("HF Qwen3 RMSNorm does not support LoRA or speculative decoding")
    if vllm_config.parallel_config.pipeline_parallel_size != 1:
        raise ValueError("HF Qwen3 RMSNorm requires pipeline_parallel_size=1")


def _hf_forward(self, x, residual=None):
    if self.variance_size_override is not None or not self.has_weight or not self.pass_weight or not self.pass_weight_add:
        raise ValueError("HF Qwen3 RMSNorm requires full variance and an ordinary gamma weight")
    return hf_qwen3_rms_norm(x, self.weight, self.variance_epsilon, residual)


def monkey_patch_hf_qwen3_rms_norm():
    """Capture the flag during construction; leave default instances untouched."""
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    if getattr(RMSNorm.__init__, "_prime_hf_qwen3_norm", False):
        return
    original_init = RMSNorm.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        config = get_current_vllm_config()
        if not (config.additional_config or {}).get("hf_qwen3_rms_norm", False):
            return
        validate_hf_qwen3_norm_config(config)
        if type(self) is not RMSNorm:
            raise ValueError("HF Qwen3 RMSNorm does not support alternate norm classes")
        if self.variance_size_override is not None or not self.has_weight or self.weight.dtype != torch.bfloat16:
            raise ValueError("HF Qwen3 RMSNorm requires full variance and BF16 gamma weights")
        # CustomOp caches dispatch during __init__; replacing forward_native alone
        # would leave CUDA/ROCm dispatch on its original implementation.
        self._forward_method = MethodType(_hf_forward, self)
        self._prime_hf_qwen3_norm_enabled = True

    patched_init._prime_hf_qwen3_norm = True
    RMSNorm.__init__ = patched_init

    original_load = BaseModelLoader.load_model

    def patched_load(self, vllm_config, model_config, prefix=""):
        enabled = (vllm_config.additional_config or {}).get("hf_qwen3_rms_norm", False)
        if enabled:
            validate_hf_qwen3_norm_config(vllm_config)
        model = original_load(self, vllm_config, model_config, prefix)
        if enabled:
            norms = [module for module in model.modules() if isinstance(module, RMSNorm)]
            expected = 4 * model_config.hf_config.num_hidden_layers + 1
            if len(norms) != expected or not all(getattr(norm, "_prime_hf_qwen3_norm_enabled", False) for norm in norms):
                raise ValueError(f"HF Qwen3 RMSNorm coverage mismatch: expected {expected} patched norms, found {len(norms)}")
            logging.getLogger(__name__).warning("HF Qwen3 RMSNorm experiment enabled on all %d norms", len(norms))
        return model

    BaseModelLoader.load_model = patched_load
