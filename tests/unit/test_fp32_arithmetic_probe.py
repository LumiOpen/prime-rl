"""CPU reference/control sensitivity; these tests do not qualify GPU arithmetic."""

import math

import pytest
import torch

from prime_rl.utils import fp32_arithmetic_probe as probe


@pytest.mark.parametrize("rows", [1, 4])
def test_decode_linear_reference_control_and_mutation(rows):
    inputs, weight = probe.decode_linear_inputs(rows)
    assert inputs.shape == (rows, 1024) and weight.shape == (64, 1024)
    assert inputs.is_contiguous() and weight.is_contiguous()
    reference = inputs.double() @ weight.double().T
    control = probe.round_tf32(inputs).double() @ probe.round_tf32(weight).double().T
    expected = torch.full((rows, 64), 0.125, dtype=torch.float64)
    expected[:, 1::2] *= -1
    expected[1::2] *= -1
    assert torch.equal(reference, expected) and torch.equal(control, torch.zeros_like(control))
    # This checks only the reference/control policy, not the native GPU dispatch.
    assert probe.assess(reference.float(), reference, control)["passed"]
    actual = reference.float()
    actual[0, 0] += 2 * probe.ABSOLUTE_ERROR_LIMIT
    assert not probe.assess(actual, reference, control)["passed"]
    assert not probe.assess(control.float(), reference, control)["passed"]


@pytest.mark.parametrize("rows", [0, 2, 8, True])
def test_decode_linear_rejects_unreviewed_shape(rows):
    with pytest.raises(ValueError, match="M=1 or M=4"):
        probe.decode_linear_inputs(rows)


def test_gemm_fp64_reference_rejects_tf32_operand_control():
    left, right = probe.gemm_inputs()
    assert left.shape == (64, 1024) and right.shape == (1024, 64)
    reference = left.double() @ right.double()
    control = probe.round_tf32(left).double() @ probe.round_tf32(right).double()
    result = probe.assess(left @ right, reference, control)
    assert result["passed"]
    assert result["max_absolute_error"] == 0
    assert result["control_max_absolute_error"] >= probe.MIN_CONTROL_ERROR
    assert not probe.assess(control, reference, control)["passed"]


@pytest.mark.parametrize("head_size,num_heads,num_kv_heads", [(16, 1, 1), (64, 4, 2), (128, 16, 4)])
@pytest.mark.parametrize("case,stage", [("qk_resolution", "qk"), ("pv_resolution", "pv")])
def test_fp32_attention_reference_and_reduced_controls_are_sensitive(head_size, num_heads, num_kv_heads, case, stage):
    q, k, v = probe.attention_inputs(head_size, num_heads, num_kv_heads, case)
    scale = head_size**-0.5
    reference = probe.attention_reference(q, k, v, scale)
    control = probe.attention_reference(q, k, v, scale, reduced_stage=stage)
    query = q.transpose(0, 1)
    key = k.repeat_interleave(num_heads // num_kv_heads, dim=1).transpose(0, 1)
    value = v.repeat_interleave(num_heads // num_kv_heads, dim=1).transpose(0, 1)
    scores = (query @ key.transpose(-2, -1)) * scale
    scores.masked_fill_(torch.ones(4, 4, dtype=torch.bool).triu(1), -math.inf)
    actual = (torch.softmax(scores, dim=-1) @ value).transpose(0, 1)
    result = probe.assess(actual, reference, control)
    assert result["passed"], result
    assert not probe.assess(control, reference, control)["passed"]


def test_tf32_rounding_uses_nearest_even_and_preserves_sign():
    value = torch.tensor([1.0, 1 + 2**-12, 1 + 2**-11, 1 + 3 * 2**-11, -1 - 2**-12], dtype=torch.float32)
    expected = torch.tensor([1.0, 1.0, 1.0, 1 + 2**-9, -1.0], dtype=torch.float32)
    assert torch.equal(probe.round_tf32(value), expected)


@pytest.mark.parametrize("value", [torch.tensor([float("nan")]), torch.tensor([float("inf")]), torch.ones(1).double()])
def test_reduced_control_rejects_invalid_input(value):
    with pytest.raises(ValueError, match="finite FP32"):
        probe.round_tf32(value)


@pytest.mark.parametrize(
    "fault", ["shape", "reference_dtype", "reference_nan", "control_nan", "actual_nan", "weak_control"]
)
def test_reference_and_control_failures_cannot_pass(fault):
    reference = torch.tensor([1.0], dtype=torch.float64)
    actual, control = torch.tensor([1.0]), torch.tensor([1.1], dtype=torch.float64)
    if fault == "shape":
        actual = torch.ones(2)
    elif fault == "reference_dtype":
        reference = reference.float()
    elif fault == "reference_nan":
        reference.fill_(float("nan"))
    elif fault == "control_nan":
        control.fill_(float("nan"))
    elif fault == "actual_nan":
        actual.fill_(float("nan"))
    else:
        control = reference.clone()
    if fault in {"actual_nan", "weak_control"}:
        assert not probe.assess(actual, reference, control)["passed"]
    else:
        with pytest.raises(ValueError):
            probe.assess(actual, reference, control)


@pytest.mark.parametrize(
    "arguments",
    [(15, 1, 1, "qk_resolution"), (16, 3, 2, "qk_resolution"), (16, 1, 0, "qk_resolution"), (16, 1, 1, "unknown")],
)
def test_unsupported_attention_case_rejected(arguments):
    with pytest.raises(ValueError):
        probe.attention_inputs(*arguments)


def test_unknown_attention_control_rejected():
    q, k, v = probe.attention_inputs(16, 1, 1, "qk_resolution")
    with pytest.raises(ValueError, match="Unknown reduced"):
        probe.attention_reference(q, k, v, 0.25, reduced_stage="other")


def test_cpu_run_cannot_claim_actual_worker_proof(tmp_path):
    if torch.cuda.is_available():
        pytest.skip("This negative control targets the CPU-only development environment")
    with pytest.raises(ValueError, match="Actual ROCm"):
        probe.run_fp32_arithmetic_probe(None, tmp_path / "must-not-exist")
    assert not (tmp_path / "must-not-exist").exists()


@pytest.mark.parametrize("case", ["qk_resolution", "pv_resolution"])
def test_attention_reference_matches_independent_closed_form(case):
    q, k, v = probe.attention_inputs(128, 4, 2, case)
    scale, epsilon = 128**-0.5, 2**-12
    reference = probe.attention_reference(q, k, v, scale)
    if case == "qk_resolution":
        a = 64 * epsilon * scale
        expected = [1, math.tanh(a), (2 * math.exp(a) - math.exp(-a)) / (2 * math.exp(a) + math.exp(-a)), math.tanh(a)]
    else:
        expected = [1 + epsilon, epsilon / 2, (1 + 2 * epsilon) / 3, epsilon / 2]
    for row, value in enumerate(expected):
        assert (reference[row] - value).abs().max().item() < 1e-15


def test_v2_screen_allows_cpu_sdpa_operation_order_rounding():
    q, k, v = probe.attention_inputs(128, 16, 4, "qk_resolution")
    reference = probe.attention_reference(q, k, v, 128**-0.5)
    control = probe.attention_reference(q, k, v, 128**-0.5, reduced_stage="qk")
    actual = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1),
        k.repeat_interleave(4, dim=1).transpose(0, 1),
        v.repeat_interleave(4, dim=1).transpose(0, 1),
        is_causal=True,
        scale=128**-0.5,
    ).transpose(0, 1)
    assert probe.POLICY == "fp32-adversarial-arithmetic-v2"
    assert probe.assess(actual, reference, control)["passed"]


def test_pv_control_rounds_native_unnormalized_operand_before_division():
    q, k, v = probe.attention_inputs(128, 4, 2, "pv_resolution")
    control = probe.attention_reference(q, k, v, 128**-0.5, reduced_stage="pv")
    for row, expected in enumerate([1, 0, 1 / 3, 0]):
        assert (control[row] - expected).abs().max().item() < 1e-15
    reference = probe.attention_reference(q, k, v, 128**-0.5)
    assert (control - reference).abs().max().item() == 2**-12
