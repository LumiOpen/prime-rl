import json
from types import SimpleNamespace as NS

import pytest
import torch
from safetensors.torch import load_file
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3Model, Qwen3RMSNorm

from prime_rl.inference.hf_transformers_ops import inspect_hf_qwen3_modules, validate_transformers_qwen3
from prime_rl.utils.hidden_observer import HiddenObserver


@pytest.fixture(autouse=True)
def disable_hub_kernels(monkeypatch):
    monkeypatch.setenv("USE_HUB_KERNELS", "NO")


def configuration():
    return NS(
        model_config=NS(
            model_impl="transformers",
            hf_config=NS(
                model_type="qwen3", architectures=["Qwen3ForCausalLM"], num_attention_heads=4, num_key_value_heads=2
            ),
            dtype=torch.bfloat16,
            enforce_eager=True,
            quantization=None,
        ),
        compilation_config=NS(mode=0),
        load_config=NS(load_format="auto"),
        quant_config=None,
        lora_config=None,
        speculative_config=None,
        parallel_config=NS(pipeline_parallel_size=1, tensor_parallel_size=1, data_parallel_size=1),
        additional_config={},
    )


def model():
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    return Qwen3Model(config).to(torch.bfloat16)


def test_actual_hf_module_inventory():
    actual = model()
    inventory = inspect_hf_qwen3_modules(actual, 2)
    assert len(inventory) == 16
    assert sum(name.endswith(("layernorm", "q_norm", "k_norm")) or name == "norm" for name in inventory) == 9
    assert type(actual.layers[0].mlp) is Qwen3MLP
    assert type(actual.norm) is Qwen3RMSNorm
    validate_transformers_qwen3(configuration())


def test_explicit_fp32_preserves_actual_hf_modules(monkeypatch):
    monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
    c = configuration()
    c.model_config.dtype = torch.float32
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        validate_transformers_qwen3(c)
        inspect_hf_qwen3_modules(model().float(), 2)
        c.additional_config["fp32_lm_head"] = True
        with pytest.raises(ValueError, match="native FP32 head"):
            validate_transformers_qwen3(c)
        c.additional_config.clear()
        monkeypatch.setenv("TRITON_F32_DEFAULT", "tf32")
        with pytest.raises(ValueError, match="TRITON_F32_DEFAULT"):
            validate_transformers_qwen3(c)
        monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
        torch.set_float32_matmul_precision("high")
        with pytest.raises(ValueError, match="highest"):
            validate_transformers_qwen3(c)
        torch.set_float32_matmul_precision("highest")
        monkeypatch.setenv("HIPBLASLT_ALLOW_TF32", "1")
        with pytest.raises(ValueError, match="TF32 environment"):
            validate_transformers_qwen3(c)
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.parametrize("mutation", ["norm", "mlp", "missing_layer"])
def test_replaced_operations_reject(mutation):
    actual = model()
    if mutation == "norm":
        actual.norm = torch.nn.RMSNorm(32)
    elif mutation == "mlp":
        actual.layers[0].mlp = torch.nn.Identity()
    else:
        del actual.layers[-1]
    with pytest.raises(ValueError, match="replaced or is missing"):
        inspect_hf_qwen3_modules(actual, 2)


@pytest.mark.parametrize(
    "mutation",
    [
        "backend",
        "moe",
        "architecture",
        "dtype",
        "eager",
        "compile",
        "loader",
        "quant",
        "lora",
        "speculative",
        "pipeline",
        "norm_patch",
    ],
)
def test_unsupported_configuration_rejects(mutation):
    c = configuration()
    if mutation == "backend":
        c.model_config.model_impl = "vllm"
    elif mutation == "moe":
        c.model_config.hf_config.model_type = "qwen3_moe"
    elif mutation == "architecture":
        c.model_config.hf_config.architectures = ["OtherModel"]
    elif mutation == "dtype":
        c.model_config.dtype = torch.float16
    elif mutation == "eager":
        c.model_config.enforce_eager = False
    elif mutation == "compile":
        c.compilation_config.mode = 3
    elif mutation == "loader":
        c.load_config.load_format = "custom"
    elif mutation == "quant":
        c.quant_config = object()
    elif mutation == "lora":
        c.lora_config = object()
    elif mutation == "speculative":
        c.speculative_config = object()
    elif mutation == "pipeline":
        c.parallel_config.pipeline_parallel_size = 2
    else:
        c.additional_config["hf_qwen3_rms_norm"] = True
    with pytest.raises(ValueError):
        validate_transformers_qwen3(c)


def test_hub_kernel_policy_rejects_missing_or_late_disable(monkeypatch):
    from transformers.integrations import hub_kernels

    monkeypatch.delenv("USE_HUB_KERNELS")
    with pytest.raises(ValueError, match="before importing"):
        validate_transformers_qwen3(configuration())
    monkeypatch.setenv("USE_HUB_KERNELS", "NO")
    monkeypatch.setattr(hub_kernels, "_kernels_enabled", True)
    with pytest.raises(ValueError, match="enabled at import"):
        inspect_hf_qwen3_modules(model(), 2)


@pytest.mark.parametrize("name", ["norm", "layers.0.mlp", "layers.0.self_attn", "layers.0"])
def test_same_class_with_replaced_forward_rejects(name):
    from types import MethodType

    actual = model()
    module = actual.get_submodule(name)
    module.forward = MethodType(lambda self, x: x, module)
    with pytest.raises(ValueError, match="forward was replaced"):
        inspect_hf_qwen3_modules(actual, 2)


def test_class_level_forward_replacement_rejects(monkeypatch):
    actual = model()
    monkeypatch.setattr(Qwen3MLP, "forward", lambda self, x: x)
    with pytest.raises(ValueError, match="class level"):
        inspect_hf_qwen3_modules(actual, 2)


@pytest.mark.parametrize("tp,dp", [(4, 1), (1, 2)])
def test_unsupported_parallelism_rejects(tp, dp):
    config = configuration()
    config.parallel_config.tensor_parallel_size = tp
    config.parallel_config.data_parallel_size = dp
    with pytest.raises(ValueError, match="requires"):
        validate_transformers_qwen3(config)


class Wrapper(torch.nn.Module):
    def __init__(self, repeats=1, missing_token=False):
        super().__init__()
        self.model = model()
        self.repeats, self.missing_token = repeats, missing_token

    def forward(self, input_ids, positions):
        ids = input_ids[:-1] if self.missing_token else input_ids
        return self.model.norm(self.model.embed_tokens(ids)[None].repeat(self.repeats, 1, 1))


@pytest.mark.parametrize("kwargs", [False, True])
def test_singleton_batch_capture_keeps_every_token_and_raw_norm_row(tmp_path, kwargs):
    actual = Wrapper()
    ids, positions = torch.tensor([1, 3, 7]), torch.tensor([80, 81, 82])
    expected = actual(ids, positions)
    observer = HiddenObserver(actual, tmp_path / "capture", {}, sampler=True)
    observed = actual(input_ids=ids, positions=positions) if kwargs else actual(ids, positions)
    observer.close()
    metadata = json.loads((tmp_path / "capture/forward-000001.json").read_text())
    tensors = load_file(tmp_path / "capture/forward-000001.safetensors")
    assert metadata["row_layout"] == "outer_flat_tokens_inner_singleton_batch"
    assert metadata["source_layout"]["input_ids"]["shape"] == [3]
    assert metadata["source_layout"]["norm_input"]["shape"] == [1, 3, 32]
    assert tensors["input_ids"].shape == tensors["positions"].shape == (1, 3)
    assert torch.equal(tensors["input_ids"][0], ids)
    assert torch.equal(tensors["positions"][0], positions)
    assert torch.equal(tensors["norm_output"], expected)
    assert torch.equal(observed, expected)


@pytest.mark.parametrize("repeats,missing_token", [(2, False), (1, True)])
def test_ambiguous_batch_or_token_count_rejects(tmp_path, repeats, missing_token):
    actual = Wrapper(repeats, missing_token)
    observer = HiddenObserver(actual, tmp_path / "capture", {}, sampler=True)
    with pytest.raises(ValueError, match="align exactly"):
        actual(torch.tensor([1, 3, 7]), torch.tensor([80, 81, 82]))
    observer.close()


def test_explicit_config_default_unchanged():
    from prime_rl.configs.inference import InferenceConfig

    assert "preserve_hf_qwen3_ops" not in InferenceConfig().to_vllm().additional_config
    enabled = InferenceConfig(preserve_hf_qwen3_ops=True)
    assert enabled.to_vllm().additional_config["preserve_hf_qwen3_ops"] is True
