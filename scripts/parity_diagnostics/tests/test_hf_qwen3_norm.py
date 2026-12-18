from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from prime_rl.inference.hf_qwen3_norm import hf_qwen3_rms_norm, validate_hf_qwen3_norm_config


@pytest.mark.parametrize("shape", [(8, 4096), (3, 4, 128)])
@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("epsilon", [1e-6, 1e-5])
def test_actual_hf_norm(shape, residual, strided, epsilon):
    generator = torch.Generator().manual_seed(1234)
    x = torch.randn(*shape, generator=generator).to(torch.bfloat16)
    delta = torch.randn(*shape, generator=generator).to(torch.bfloat16) if residual else None
    if strided:
        backing = torch.empty(*shape[:-1], shape[-1] * 2, dtype=x.dtype)
        backing[..., ::2] = x
        x = backing[..., ::2]
    norm = Qwen3RMSNorm(shape[-1], eps=epsilon).to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(1 + torch.randn(shape[-1], generator=generator) * 0.2)
    original = x.clone()
    weight = norm.weight.clone()
    expected_input = x if delta is None else x + delta
    expected = norm(expected_input)
    result = hf_qwen3_rms_norm(x, norm.weight, epsilon, delta)
    if delta is not None:
        result, returned_residual = result
        assert torch.equal(returned_residual, expected_input)
        assert returned_residual.dtype == torch.bfloat16
    assert torch.equal(result, expected)
    assert torch.equal(x, original)
    assert torch.equal(norm.weight, weight)


def test_cast_order_is_not_fp32_gamma():
    generator = torch.Generator().manual_seed(8124)
    x = torch.randn(8, 4096, generator=generator).to(torch.bfloat16)
    gamma = (1 + torch.randn(4096, generator=generator) * 0.2).to(torch.bfloat16)
    norm = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
    fused = (norm * gamma.float()).to(torch.bfloat16)
    result = hf_qwen3_rms_norm(x, gamma, 1e-6)
    assert torch.count_nonzero(result != fused) > 100


@pytest.mark.parametrize("variant", ["fp32_input", "fp32_weight", "bad_weight_shape", "bad_residual", "epsilon"])
def test_unsupported_operands_reject(variant):
    x = torch.ones(3, 128, dtype=torch.bfloat16)
    weight = torch.ones(128, dtype=torch.bfloat16)
    residual = None
    epsilon = 1e-6
    if variant == "fp32_input":
        x = x.float()
    elif variant == "fp32_weight":
        weight = weight.float()
    elif variant == "bad_weight_shape":
        weight = weight[None]
    elif variant == "bad_residual":
        residual = x.float()
    else:
        epsilon = float("nan")
    with pytest.raises(ValueError):
        hf_qwen3_rms_norm(x, weight, epsilon, residual)


def config():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen3", architectures=["Qwen3ForCausalLM"]),
            dtype=torch.bfloat16, enforce_eager=True, quantization=None,
        ),
        quant_config=None, lora_config=None, speculative_config=None,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        compilation_config=SimpleNamespace(mode=0), load_config=SimpleNamespace(load_format="safetensors"),
    )


def test_supported_config():
    validate_hf_qwen3_norm_config(config())


@pytest.mark.parametrize("variant", ["moe", "other_arch", "dtype", "compile", "explicit_compile", "loader", "quant", "lora", "speculate", "pipeline"])
def test_unsupported_config_reject(variant):
    value = config()
    if variant == "moe":
        value.model_config.hf_config.model_type = "qwen3_moe"
    elif variant == "other_arch":
        value.model_config.hf_config.architectures = ["OtherForCausalLM"]
    elif variant == "dtype":
        value.model_config.dtype = torch.float16
    elif variant == "compile":
        value.model_config.enforce_eager = False
    elif variant == "explicit_compile":
        value.compilation_config.mode = 3
    elif variant == "loader":
        value.load_config.load_format = "tensorizer"
    elif variant == "quant":
        value.quant_config = object()
    elif variant == "lora":
        value.lora_config = object()
    elif variant == "speculate":
        value.speculative_config = object()
    else:
        value.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError):
        validate_hf_qwen3_norm_config(value)


def test_explicit_config_flag_preserves_default():
    from prime_rl.configs.inference import InferenceConfig

    default = InferenceConfig()
    assert default.enable_hf_qwen3_rms_norm is False
    assert "hf_qwen3_rms_norm" not in default.to_vllm().additional_config
    enabled = InferenceConfig(enable_hf_qwen3_rms_norm=True)
    assert enabled.to_vllm().additional_config["hf_qwen3_rms_norm"] is True
