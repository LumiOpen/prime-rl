"""CPU algebra and gradients for the independently configured reference-KL component."""

import math
import tomllib

import pytest
import tomli_w
import torch

from prime_rl.configs.trainer import DefaultLossConfig, RefKLLossConfig, TrainerConfig
from prime_rl.trainer.rl.loss import LossInputs, compute_loss, ref_kl_loss_fn, setup_rl_loss_fn
from prime_rl.utils.config import to_toml_dict


def inputs(trainer, sampler, teacher, mask=None, weights=None):
    return LossInputs(
        trainer_logprobs=torch.tensor(trainer, dtype=torch.float64, requires_grad=True),
        inference_logprobs=torch.tensor(sampler, dtype=torch.float64),
        ref_logprobs=torch.tensor(teacher, dtype=torch.float64),
        advantages=torch.full((len(trainer),), 999.0, dtype=torch.float64),
        loss_mask=torch.tensor(mask if mask is not None else [True] * len(trainer)),
        loss_weights=torch.tensor(weights, dtype=torch.float64) if weights is not None else None,
    )


def test_default_values_and_gradients_match_the_retained_native_equation():
    value = inputs(
        [-3, -1, -4, -2],
        [-0.3, -2, -2, -1],
        [-1, -0.5, -2, -3],
        mask=[True, True, False, True],
        weights=[0.7, 1.0, 0.0, 2.0],
    )
    t = value.trainer_logprobs.detach().clone().requires_grad_()
    s, r, m = value.inference_logprobs, value.ref_logprobs, value.loss_mask
    keep = m & ~((t.exp() - s.exp()) < -0.2)
    expected = ((-(keep * (r - t).detach() * (t - s).exp()) + 1e-3 * (m * (t - s) ** 2)) * value.loss_weights).sum()
    expected.backward()
    actual = ref_kl_loss_fn(value)
    actual.loss.backward()
    assert torch.equal(actual.loss, expected)
    assert torch.equal(value.trainer_logprobs.grad, t.grad)


def test_beta_point_two_matches_hand_calculated_on_policy_signal():
    # Two on-policy action tokens: teacher/current ratios 2 and 1/2.
    value = inputs([math.log(0.25), math.log(0.5)], [math.log(0.25), math.log(0.5)], [math.log(0.5), math.log(0.25)])
    config = RefKLLossConfig(beta=0.2, mismatch_kl_coef=0, probability_drop_threshold=None)
    result = ref_kl_loss_fn(value, config)
    result.loss.backward()
    assert result.loss.item() == pytest.approx(0.0, abs=1e-15)
    assert value.trainer_logprobs.grad.tolist() == pytest.approx([-0.2 * math.log(2), 0.2 * math.log(2)])


@pytest.mark.parametrize("ratio", [0.5, 2.0, 4.0])
def test_truncated_importance_weight_retains_gradient_at_and_above_cap(ratio):
    # Live probability .2, teacher .4; sampler controls the independent IS ratio.
    value = inputs([math.log(0.2)], [math.log(0.2 / ratio)], [math.log(0.4)])
    config = RefKLLossConfig(beta=0.2, mismatch_kl_coef=0, probability_drop_threshold=None, importance_ratio_cap=2)
    result = ref_kl_loss_fn(value, config)
    result.loss.backward()
    expected = -0.2 * math.log(2) * min(ratio, 2)
    assert result.loss.item() == pytest.approx(expected)
    assert value.trainer_logprobs.grad.item() == pytest.approx(expected)


def test_probability_mask_and_mismatch_penalty_are_independent():
    value = inputs([math.log(0.1)], [math.log(0.5)], [math.log(0.4)])
    masked = ref_kl_loss_fn(value, RefKLLossConfig(beta=0.2, mismatch_kl_coef=0.03))
    assert masked.loss.item() == pytest.approx(0.03 * math.log(0.2) ** 2)
    unmasked = ref_kl_loss_fn(value, RefKLLossConfig(beta=0.2, mismatch_kl_coef=0, probability_drop_threshold=None))
    assert unmasked.loss.item() == pytest.approx(-0.2 * math.log(4) * 0.2)


def test_cap_mask_mismatch_and_component_weights_have_independent_gradients():
    # First token loses its PG term; second exceeds the ratio cap; third is
    # outside the component; fourth is below the cap with a non-unit weight.
    trainer = [math.log(p) for p in (0.1, 0.4, 0.2, 0.2)]
    sampler = [math.log(p) for p in (0.5, 0.1, 0.1, 0.4)]
    teacher = [math.log(p) for p in (0.4, 0.8, 0.4, 0.4)]
    weights, mask = [0.7, 2.0, 3.0, 0.5], [True, True, False, True]
    value = inputs(trainer, sampler, teacher, mask=mask, weights=weights)
    config = RefKLLossConfig(beta=0.2, mismatch_kl_coef=0.03, importance_ratio_cap=2)
    result = ref_kl_loss_fn(value, config)
    result.loss.backward()
    expected_loss, expected_gradient = 0.0, []
    for t, s, r, w, member in zip(trainer, sampler, teacher, weights, mask, strict=True):
        delta = t - s
        keep = member and math.exp(t) - math.exp(s) >= -0.2
        pg = -0.2 * (r - t) * min(math.exp(delta), 2) if keep else 0.0
        expected_loss += w * (pg + (0.03 * delta**2 if member else 0.0))
        expected_gradient.append(w * (pg + (0.06 * delta if member else 0.0)))
    assert result.loss.item() == pytest.approx(expected_loss)
    assert value.trainer_logprobs.grad.tolist() == pytest.approx(expected_gradient)
    assert value.trainer_logprobs.grad[0].item() == pytest.approx(0.7 * 0.06 * math.log(0.2))
    assert value.trainer_logprobs.grad[2].item() == 0.0


def test_inactive_large_cap_preserves_loss_and_gradient():
    args = ([-2.0, -1.0, -4.0], [-1.0, -3.0, -2.0], [-1.0, -0.5, -3.0])
    losses, gradients = [], []
    for cap in (None, 1e6):
        value = inputs(*args, weights=[0.3, 2.0, 0.5])
        loss = ref_kl_loss_fn(value, RefKLLossConfig(beta=0.2, importance_ratio_cap=cap)).loss
        loss.backward()
        losses.append(loss.detach())
        gradients.append(value.trainer_logprobs.grad)
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)


def test_actual_component_dispatch_consumes_reference_settings_and_global_denominator():
    value = inputs([math.log(0.25), math.log(0.25), math.log(0.25)], [math.log(0.25)] * 3, [math.log(0.5)] * 3)
    loss, _ = compute_loss(
        trainer_logprobs=[value.trainer_logprobs],
        inference_logprobs=[value.inference_logprobs],
        ref_logprobs=[value.ref_logprobs],
        advantages=[value.advantages],
        loss_mask=[torch.tensor([False, True, True])],
        rl_weights=[torch.zeros(3)],
        ce_weights=None,
        ref_kl_weights=[torch.tensor([0.0, 1.0, 1.0])],
        rl_loss_fn=setup_rl_loss_fn(DefaultLossConfig(kl_tau=999)),
        rl_scale=1,
        ce_scale=1,
        ref_kl_scale=2,
        ref_kl_config=RefKLLossConfig(beta=0.2, mismatch_kl_coef=0, probability_drop_threshold=None),
    )
    loss.backward()
    assert loss.item() == pytest.approx(-0.2 * math.log(2))
    assert value.trainer_logprobs.grad.tolist() == pytest.approx([0.0, -0.1 * math.log(2), -0.1 * math.log(2)])


@pytest.mark.parametrize(
    "field,value",
    [
        ("beta", -1),
        ("beta", float("nan")),
        ("beta", float("inf")),
        ("mismatch_kl_coef", -1),
        ("mismatch_kl_coef", float("nan")),
        ("probability_drop_threshold", -1),
        ("probability_drop_threshold", float("inf")),
        ("importance_ratio_cap", 0),
        ("importance_ratio_cap", float("nan")),
        ("importance_ratio_cap", float("inf")),
    ],
)
def test_reference_config_rejects_invalid_coefficients(field, value):
    with pytest.raises(ValueError):
        RefKLLossConfig(**{field: value})


def test_opt_in_configuration_roundtrips_explicit_disabled_controls():
    config = TrainerConfig(
        ref_kl=RefKLLossConfig(beta=0.2, mismatch_kl_coef=0, probability_drop_threshold=None, importance_ratio_cap=None)
    )
    text = tomli_w.dumps(to_toml_dict(config))
    assert 'probability_drop_threshold = "None"' in text
    assert TrainerConfig.model_validate(tomllib.loads(text)).ref_kl == config.ref_kl


def test_equal_teacher_policy_and_sampler_has_zero_signal():
    value = inputs([-1, -2], [-1, -2], [-1, -2])
    loss = ref_kl_loss_fn(value, RefKLLossConfig(beta=0.2, mismatch_kl_coef=0, probability_drop_threshold=None)).loss
    loss.backward()
    assert loss.item() == 0 and torch.equal(value.trainer_logprobs.grad, torch.zeros(2, dtype=torch.float64))
