"""CPU numerical qualification; native GPU kernel/fit qualification is separate."""

import importlib.util
import warnings
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError
from transformers import PretrainedConfig

from prime_rl.configs.trainer import ModelConfig

# Load the actual algorithm without eagerly importing optional GPU model families.
_spec = importlib.util.spec_from_file_location(
    "prime_fp32_lm_head_under_test",
    Path(__file__).resolve().parents[4] / "src/prime_rl/trainer/models/layers/lm_head.py",
)
head = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(head)


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def gpu_policy(monkeypatch):
    matmul = SimpleNamespace(
        fp32_precision="ieee",
        allow_tf32=False,
        allow_fp16_accumulation=False,
        allow_fp16_reduced_precision_reduction=False,
        allow_bf16_reduced_precision_reduction=False,
    )
    monkeypatch.setattr(torch.backends.cuda, "matmul", matmul)
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "highest")
    monkeypatch.setattr(torch.version, "hip", None)
    return matmul


def dense_reference(hidden, weight, labels, temperature):
    # An independent dense autograd expression, with no online/chunked reductions.
    logits = hidden.float() @ weight.float().T
    scaled = logits / temperature.unsqueeze(-1)
    all_logprobs = torch.log_softmax(scaled, dim=-1)
    logprobs = all_logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    entropy = -(torch.softmax(scaled, dim=-1) * all_logprobs).sum(-1)
    return logprobs, entropy


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("vocab", [37, 8201])
@pytest.mark.parametrize("token_chunk", [1, 3, 32])
@pytest.mark.parametrize("train_hidden,train_weight", [(True, True), (False, True), (True, False)])
def test_fp32_values_and_gradients_match_dense(dtype, vocab, token_chunk, train_hidden, train_weight):
    generator = torch.Generator().manual_seed(8327)
    hidden_data = (torch.randn(2, 5, 16, generator=generator) * 0.3).to(dtype)
    weight_data = (torch.randn(vocab, 16, generator=generator) * 0.3).to(dtype)
    labels = torch.tensor([[0, vocab - 1, 3, 5, 9], [7, 4, 2, 1, 6]])
    if vocab > 8192:
        labels[1, 0:2] = torch.tensor([8191, 8192])
    temperature = torch.tensor([[0.4, 0.7, 1.0, 1.3, 2.0], [2.5, 0.5, 1.7, 0.9, 1.1]])
    loss_weights = torch.tensor([[0.3, -0.7, 1.1, 0.0, -1.9], [0.6, -0.8, 0.2, 1.3, -0.4]])
    reference_hidden = hidden_data.clone().requires_grad_(train_hidden)
    reference_weight = weight_data.clone().requires_grad_(train_weight)
    reference_logprobs, reference_entropy = dense_reference(reference_hidden, reference_weight, labels, temperature)
    (reference_logprobs * loss_weights).sum().backward()

    hidden = hidden_data.clone().requires_grad_(train_hidden)
    module = head.FusedOutputLinear(16, vocab, token_chunk, fp32_output=True)
    module.weight = torch.nn.Parameter(weight_data.clone(), requires_grad=train_weight)
    actual = module(hidden, labels, temperature)
    (actual["logprobs"] * loss_weights).sum().backward()

    for name, expected in [("logprobs", reference_logprobs), ("entropy", reference_entropy)]:
        assert actual[name].dtype == torch.float32
        assert torch.isfinite(actual[name]).all()
        torch.testing.assert_close(actual[name], expected, rtol=1e-6, atol=4e-6)
    for actual_gradient, reference_gradient, enabled in [
        (hidden.grad, reference_hidden.grad, train_hidden),
        (module.weight.grad, reference_weight.grad, train_weight),
    ]:
        if enabled:
            assert actual_gradient.dtype == dtype
            assert torch.isfinite(actual_gradient).all()
            # FP32 reduction ordering may differ; low-precision gradients round only once.
            torch.testing.assert_close(
                actual_gradient,
                reference_gradient,
                rtol=max(1e-5, 2 * torch.finfo(dtype).eps),
                atol=2e-7,
            )
        else:
            assert actual_gradient is None
            assert reference_gradient is None


def test_fp32_head_disables_cpu_autocast_for_forward_and_backward():
    torch.manual_seed(15)
    module = head.FusedOutputLinear(8, 41, 3, fp32_output=True)
    hidden = torch.randn(2, 3, 8, requires_grad=True)
    labels = torch.tensor([[0, 3, 40], [7, 23, 1]])
    temperature = torch.ones(2, 3)
    reference_hidden = hidden.detach().clone().requires_grad_()
    reference_weight = module.weight.detach().clone().requires_grad_()
    reference_logprobs, _ = dense_reference(reference_hidden, reference_weight, labels, temperature)
    reference_logprobs.sum().backward()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = module(hidden, labels, temperature)
        actual["logprobs"].sum().backward()
    torch.testing.assert_close(actual["logprobs"], reference_logprobs, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(module.weight.grad, reference_weight.grad, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype,large", [(torch.bfloat16, 256.0), (torch.float16, 2048.0)])
def test_fp32_weight_gradient_keeps_small_contributions_between_cancelling_chunks(dtype, large):
    hidden = torch.full((1, 3, 1), 0.25, dtype=dtype)
    labels = torch.zeros(1, 3, dtype=torch.long)
    temperature = torch.ones(1, 3)
    upstream = torch.tensor([[large, 1.0, -large]])
    weight = torch.zeros(2, 1, dtype=dtype, requires_grad=True)
    logprobs, _ = dense_reference(hidden, weight, labels, temperature)
    (logprobs * upstream).sum().backward()
    torch.testing.assert_close(weight.grad, torch.tensor([[0.125], [-0.125]], dtype=dtype), rtol=0, atol=0)
    for fp32_output in [True, False]:
        module = head.FusedOutputLinear(1, 2, 1, fp32_output=fp32_output)
        module.weight = torch.nn.Parameter(torch.zeros(2, 1, dtype=dtype))
        output = module(hidden, labels, temperature)
        (output["logprobs"] * upstream).sum().backward()
        if fp32_output:
            torch.testing.assert_close(module.weight.grad, weight.grad, rtol=0, atol=0)
        else:
            assert not torch.equal(module.weight.grad, weight.grad)


def test_omitted_flag_matches_explicit_default_values_and_gradients():
    torch.manual_seed(20)
    default = head.FusedOutputLinear(8, 37, 3).bfloat16()
    explicit = head.FusedOutputLinear(8, 37, 3, fp32_output=False).bfloat16()
    explicit.load_state_dict(default.state_dict())
    hidden = torch.randn(2, 5, 8).bfloat16().requires_grad_()
    duplicate = hidden.detach().clone().requires_grad_()
    labels = torch.randint(0, 37, (2, 5))
    temperature = torch.ones(2, 5)
    outputs = [default(hidden, labels, temperature), explicit(duplicate, labels, temperature)]
    for output in outputs:
        output["logprobs"].sum().backward()
    for name in ["logprobs", "entropy"]:
        torch.testing.assert_close(outputs[0][name], outputs[1][name], rtol=0, atol=0)
    torch.testing.assert_close(hidden.grad, duplicate.grad, rtol=0, atol=0)
    torch.testing.assert_close(default.weight.grad, explicit.weight.grad, rtol=0, atol=0)


def test_fp32_head_does_not_claim_entropy_backward():
    module = head.FusedOutputLinear(2, 5, 1, fp32_output=True)
    output = module(torch.ones(1, 1, 2), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1))
    with pytest.raises(AssertionError, match="Backward through entropy"):
        output["entropy"].sum().backward()


def test_fp32_config_roundtrip_preserves_other_precision_settings():
    original = ModelConfig()
    assert original.enable_fp32_lm_head is False
    enabled = ModelConfig(enable_fp32_lm_head=True, fused_lm_head_token_chunk_size=3)
    restored = ModelConfig.model_validate_json(enabled.model_dump_json())
    assert restored.enable_fp32_lm_head is True
    assert restored.fused_lm_head_token_chunk_size == 3
    assert restored.optimization_dtype == original.optimization_dtype
    assert restored.reduce_dtype == original.reduce_dtype
    assert ModelConfig(fused_lm_head_token_chunk_size="disabled").enable_fp32_lm_head is False


@pytest.mark.parametrize("chunk", ["disabled", 0, -3])
def test_fp32_config_rejects_non_fused_head(chunk):
    with pytest.raises(ValidationError, match="positive fused_lm_head_token_chunk_size"):
        ModelConfig(enable_fp32_lm_head=True, fused_lm_head_token_chunk_size=chunk)


def test_fp32_config_rejects_quantization():
    with pytest.raises(ValidationError, match="does not support quantized"):
        ModelConfig(enable_fp32_lm_head=True, quantization={"type": "fp8"})


def test_injector_preserves_weight_identity_and_sets_flag():
    model = torch.nn.Module()
    model.model = torch.nn.Identity()
    model.lm_head = torch.nn.Linear(4, 7, bias=False)
    model.config = PretrainedConfig()
    original_weight = model.lm_head.weight
    head.inject_prime_lm_head(model, chunk_size=2, fp32_output=True)
    assert model.lm_head.weight is original_weight
    assert model.lm_head.fp32_output is True


@pytest.mark.parametrize("chunk,softcap", [(None, None), (3, 7.0)])
def test_injector_rejects_unsupported_heads_before_mutation(chunk, softcap):
    model = torch.nn.Module()
    model.model = torch.nn.Identity()
    model.lm_head = torch.nn.Linear(4, 7, bias=False)
    model.config = PretrainedConfig(final_logit_softcapping=softcap)
    original_head = model.lm_head
    with pytest.raises(ValueError, match="fused head without logit softcapping"):
        head.inject_prime_lm_head(model, chunk_size=chunk, fp32_output=True)
    assert model.lm_head is original_head


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_gpu_projection_dispatch_requires_native_fp32_output(monkeypatch, gpu_policy, dtype):
    # Dispatch contract only: this is not evidence of a working GPU kernel.
    hidden = SimpleNamespace(dtype=dtype, device=SimpleNamespace(type="cuda"))
    transpose = object()
    weight = SimpleNamespace(dtype=dtype, t=lambda: transpose)
    calls = []
    sentinel = object()

    def mm(left, right, **kwargs):
        calls.append((left, right, kwargs))
        return sentinel

    def autocast(*, device_type, enabled):
        assert device_type == "cuda"
        assert enabled is False
        return nullcontext()

    monkeypatch.setattr(head.torch, "mm", mm)
    monkeypatch.setattr(head.torch, "autocast", autocast)
    assert head._fp32_projection(hidden, weight) is sentinel
    expected_kwargs = {} if dtype == torch.float32 else {"out_dtype": torch.float32}
    assert calls == [(hidden, transpose, expected_kwargs)]


def test_gpu_projection_does_not_fall_back_if_kernel_unsupported(monkeypatch, gpu_policy):
    hidden = SimpleNamespace(dtype=torch.bfloat16, device=SimpleNamespace(type="cuda"))
    weight = SimpleNamespace(dtype=torch.bfloat16, t=lambda: object())

    def unsupported(*args, **kwargs):
        raise RuntimeError("native FP32 output kernel unavailable")

    monkeypatch.setattr(head.torch, "autocast", lambda **kwargs: nullcontext())
    monkeypatch.setattr(head.torch, "mm", unsupported)
    with pytest.raises(RuntimeError, match="native FP32 output kernel unavailable"):
        head._fp32_projection(hidden, weight)


@pytest.mark.parametrize("dtype", [torch.float64, torch.int32])
def test_projection_rejects_unsupported_operand_dtypes(dtype):
    with pytest.raises(TypeError, match="matching FP16, BF16, or FP32"):
        head._fp32_projection(torch.ones(2, 3, dtype=dtype), torch.ones(5, 3, dtype=dtype))


def test_projection_rejects_mixed_operand_dtypes():
    with pytest.raises(TypeError, match="matching FP16, BF16, or FP32"):
        head._fp32_projection(torch.ones(2, 3), torch.ones(5, 3, dtype=torch.bfloat16))


@pytest.mark.parametrize(
    "field,value",
    [
        ("fp32_precision", "tf32"),
        ("allow_tf32", True),
        ("allow_fp16_accumulation", True),
        ("allow_fp16_reduced_precision_reduction", True),
        ("allow_bf16_reduced_precision_reduction", True),
    ],
)
def test_gpu_policy_rejects_reduced_precision_without_mutation(gpu_policy, field, value):
    setattr(gpu_policy, field, value)
    with pytest.raises(RuntimeError, match="enable_fp32_lm_head requires"):
        head.validate_fp32_lm_head_precision(torch.device("cuda"))
    assert getattr(gpu_policy, field) == value


def test_gpu_policy_rejects_global_high_precision(monkeypatch, gpu_policy):
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "high")
    with pytest.raises(RuntimeError, match="matmul_precision='highest'"):
        head.validate_fp32_lm_head_precision(torch.device("cuda"))


def test_rocm_policy_records_inapplicable_cublas_flags(monkeypatch, gpu_policy):
    monkeypatch.setattr(torch.version, "hip", "7.2")
    gpu_policy.allow_fp16_reduced_precision_reduction = True
    gpu_policy.allow_bf16_reduced_precision_reduction = True
    policy = head.validate_fp32_lm_head_precision(torch.device("cuda"))
    assert policy["rocm"] == "7.2"
    assert policy["allow_bf16_reduced_precision_reduction"] is True
    assert policy["float32_matmul_precision"] == "highest"


def test_gpu_policy_rejects_inherited_tf32(monkeypatch, gpu_policy):
    gpu_policy.fp32_precision = "none"
    monkeypatch.setattr(torch.backends, "fp32_precision", "tf32")
    with pytest.raises(RuntimeError, match="IEEE FP32"):
        head.validate_fp32_lm_head_precision(torch.device("cuda"))


def test_gpu_policy_rejects_library_override(monkeypatch, gpu_policy):
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "1")
    with pytest.raises(RuntimeError, match="IEEE FP32"):
        head.validate_fp32_lm_head_precision(torch.device("cuda"))


def test_policy_reads_actual_torch_backend_attributes_without_gpu(monkeypatch):
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "highest")
    names = (
        "allow_fp16_accumulation",
        "allow_fp16_reduced_precision_reduction",
        "allow_bf16_reduced_precision_reduction",
    )
    original = {name: getattr(torch.backends.cuda.matmul, name) for name in names}
    try:
        for name in names:
            setattr(torch.backends.cuda.matmul, name, False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            policy = head.validate_fp32_lm_head_precision(torch.device("cuda"))
    finally:
        for name, value in original.items():
            setattr(torch.backends.cuda.matmul, name, value)
    assert policy["float32_matmul_precision"] == "highest"
    assert policy["allow_tf32"] is False


def test_projection_rejects_unsupported_device():
    with pytest.raises(ValueError, match="CPU reference execution and CUDA/ROCm"):
        head._fp32_projection(torch.ones(2, 3, device="meta"), torch.ones(5, 3, device="meta"))
