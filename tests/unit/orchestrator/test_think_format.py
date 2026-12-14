import asyncio
from types import SimpleNamespace

import pytest

from prime_rl.configs.algorithm import GRPOAlgoConfig, ThinkFormatPenaltyConfig
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
from prime_rl.orchestrator.algo.think_format import (
    check_rollout_think_format,
    check_think_format_text,
    check_think_format_tokens,
)

THINK_OPEN_ID = 18
THINK_CLOSE_ID = 17
EOS_ID = 4


def _make_node(
    sampled_tokens: list[int],
    *,
    content: str = "Final answer.",
    reasoning_content: str | None = None,
    prompt_prefix: list[int] | None = None,
    sampled: bool = True,
):
    prefix = prompt_prefix if prompt_prefix is not None else [1, 2, 3]
    token_ids = prefix + sampled_tokens
    mask = [False] * len(prefix) + [True] * len(sampled_tokens)
    return SimpleNamespace(
        sampled=sampled,
        token_ids=token_ids,
        mask=mask,
        message={"role": "assistant", "content": content, "reasoning_content": reasoning_content},
    )


def _make_rollout(nodes, *, reward: float = 1.0):
    assigned: list[float] = []
    r = SimpleNamespace(
        nodes=nodes,
        branches=[],
        reward=reward,
        metrics={},
        num_output_tokens=sum(sum(n.mask) for n in nodes if n.sampled),
        num_total_tokens=sum(len(n.token_ids) for n in nodes),
        num_turns=sum(1 for n in nodes if n.sampled),
        assign_advantages=lambda adv: assigned.append(adv),
    )
    r._assigned = assigned
    return r


def test_no_think_tokens_valid_and_all_violations():
    # Clean /no_think response
    ok = check_think_format_tokens(
        [100, 200, 300, EOS_ID],
        mode="no_think",
        think_start_token_id=THINK_OPEN_ID,
        think_end_token_id=THINK_CLOSE_ID,
        eos_token_ids={EOS_ID},
    )
    assert ok.valid and ok.violations == ()

    # Stray </think> draft-polish hack (observed in 85-95% of late step_185 /no_think traces)
    stray_close = check_think_format_tokens(
        [100, 200, THINK_CLOSE_ID, 300, 400, EOS_ID],
        mode="no_think",
        think_start_token_id=THINK_OPEN_ID,
        think_end_token_id=THINK_CLOSE_ID,
        eos_token_ids={EOS_ID},
    )
    assert not stray_close.valid
    assert "unexpected_think_close" in stray_close.violations

    # Full <think>...</think> block emitted in /no_think mode
    full_block = check_think_format_tokens(
        [THINK_OPEN_ID, 50, THINK_CLOSE_ID, 100, EOS_ID],
        mode="no_think",
        think_start_token_id=THINK_OPEN_ID,
        think_end_token_id=THINK_CLOSE_ID,
        eos_token_ids={EOS_ID},
    )
    assert not full_block.valid
    assert set(full_block.violations) == {"unexpected_think_open", "unexpected_think_close"}

    # Empty (EOS-only) response
    empty = check_think_format_tokens(
        [EOS_ID],
        mode="no_think",
        think_start_token_id=THINK_OPEN_ID,
        think_end_token_id=THINK_CLOSE_ID,
        eos_token_ids={EOS_ID},
    )
    assert not empty.valid and "empty_answer" in empty.violations


def test_think_tokens_valid_and_all_violations_no_prefill():
    kw = dict(
        mode="think",
        think_start_token_id=THINK_OPEN_ID,
        think_end_token_id=THINK_CLOSE_ID,
        prefill_think=False,
        eos_token_ids={EOS_ID},
    )

    # Clean <think> reasoning </think> answer
    assert check_think_format_tokens([THINK_OPEN_ID, 50, 60, THINK_CLOSE_ID, 70, EOS_ID], **kw).valid

    # Unclosed <think>
    unclosed = check_think_format_tokens([THINK_OPEN_ID, 50, 60], **kw)
    assert not unclosed.valid and "unclosed_think" in unclosed.violations

    # Second bonus <think> tag after </think>
    bonus_after = check_think_format_tokens(
        [THINK_OPEN_ID, 50, THINK_CLOSE_ID, 70, THINK_OPEN_ID, 80, THINK_CLOSE_ID, 90], **kw
    )
    assert not bonus_after.valid
    assert "extra_think_open" in bonus_after.violations
    assert "extra_think_close" in bonus_after.violations

    # Nested bonus <think> inside reasoning
    nested = check_think_format_tokens([THINK_OPEN_ID, 50, THINK_OPEN_ID, 60, THINK_CLOSE_ID, 70], **kw)
    assert not nested.valid and "extra_think_open" in nested.violations

    # Extra stray </think>
    extra_close = check_think_format_tokens([THINK_OPEN_ID, 50, THINK_CLOSE_ID, 70, THINK_CLOSE_ID, 80], **kw)
    assert not extra_close.valid and "extra_think_close" in extra_close.violations

    # Missing opening <think>
    missing_open = check_think_format_tokens([50, 60, THINK_CLOSE_ID, 70], **kw)
    assert not missing_open.valid and "missing_think_open" in missing_open.violations

    # <think> in wrong place (text before <think>)
    not_at_start = check_think_format_tokens([42, THINK_OPEN_ID, 50, THINK_CLOSE_ID, 70], **kw)
    assert not not_at_start.valid and "think_not_at_start" in not_at_start.violations

    # Reversed </think> before <think>
    reversed_tags = check_think_format_tokens([THINK_CLOSE_ID, 50, THINK_OPEN_ID, 70], **kw)
    assert not reversed_tags.valid
    assert "think_not_at_start" in reversed_tags.violations
    assert "wrong_tag_order" in reversed_tags.violations

    # Empty answer after </think> (only EOS follows)
    empty_ans = check_think_format_tokens([THINK_OPEN_ID, 50, THINK_CLOSE_ID, EOS_ID], **kw)
    assert not empty_ans.valid and "empty_answer" in empty_ans.violations


def test_think_tokens_prefill_mode():
    kw = dict(
        mode="think",
        think_start_token_id=THINK_OPEN_ID,
        think_end_token_id=THINK_CLOSE_ID,
        prefill_think=True,
        eos_token_ids={EOS_ID},
    )
    assert check_think_format_tokens([50, 60, THINK_CLOSE_ID, 70, EOS_ID], **kw).valid
    assert not check_think_format_tokens([THINK_OPEN_ID, 50, THINK_CLOSE_ID, 70], **kw).valid
    assert not check_think_format_tokens([50, 60], **kw).valid
    assert not check_think_format_tokens([50, THINK_CLOSE_ID, 70, THINK_CLOSE_ID, 80], **kw).valid


def test_text_validator_catches_all_cases():
    # Clean /think raw text
    assert check_think_format_text("<think>step 1</think>\nAnswer", mode="think").valid
    # Leading whitespace before <think> allowed
    assert check_think_format_text("  \n<think>step 1</think>\nAnswer", mode="think").valid
    # Text before <think> caught
    assert (
        "think_not_at_start" in check_think_format_text("Sure! <think>step 1</think>\nAnswer", mode="think").violations
    )
    # Second bonus <think> caught
    assert (
        "extra_think_open"
        in check_think_format_text("<think>a</think>ans<think>b</think>ans2", mode="think").violations
    )
    # Unclosed <think> caught
    assert "unclosed_think" in check_think_format_text("<think>a", mode="think").violations
    # /no_think catches literal <think>, literal </think>, and non-empty reasoning_content
    assert check_think_format_text("Plain answer", mode="no_think").valid
    assert not check_think_format_text("Draft</think>Polished", mode="no_think").valid
    assert not check_think_format_text("<think>a</think>Answer", mode="no_think").valid
    assert not check_think_format_text("Answer", mode="no_think", reasoning_content="hidden draft").valid


def test_rollout_guard_catches_split_bpe_spoofing_and_multiturn_violations():
    cfg_nt = ThinkFormatPenaltyConfig(
        mode="no_think",
        think_start_token_id=THINK_OPEN_ID,
        think_end_token_id=THINK_CLOSE_ID,
        eos_token_ids=[EOS_ID],
    )
    # No special token 18/17 in token_ids, but literal "<think>" spelled out via BPE tokens
    spoofed = _make_rollout([_make_node([10, 20, 30, EOS_ID], content="<think>secret</think>Answer")])
    res = check_rollout_think_format(spoofed, cfg_nt)
    assert not res.valid
    assert "unexpected_think_open" in res.violations
    assert "unexpected_think_close" in res.violations

    # Multi-turn /think: turn 1 valid, turn 2 has bonus <think> -> rollout fails
    cfg_thk = ThinkFormatPenaltyConfig(
        mode="think",
        think_start_token_id=THINK_OPEN_ID,
        think_end_token_id=THINK_CLOSE_ID,
        prefill_think=False,
        eos_token_ids=[EOS_ID],
    )
    # Truncated unclosed <think> where parser leaves raw "<think>..." in content
    # must report ONLY unclosed_think (not spurious extra_think_open).
    unclosed_raw = _make_rollout(
        [_make_node([THINK_OPEN_ID, 10, 20], content="<think>still thinking", reasoning_content=None)]
    )
    unclosed_res = check_rollout_think_format(unclosed_raw, cfg_thk)
    assert not unclosed_res.valid
    assert unclosed_res.violations == ("unclosed_think",)

    turn1 = _make_node([THINK_OPEN_ID, 10, THINK_CLOSE_ID, 20, EOS_ID], content="Turn 1 ok", reasoning_content="t1")
    turn2 = _make_node(
        [THINK_OPEN_ID, 10, THINK_CLOSE_ID, 20, THINK_OPEN_ID, 30, THINK_CLOSE_ID, 40, EOS_ID],
        content="Turn 2 hacked",
        reasoning_content="t2",
    )
    mt_rollout = _make_rollout([turn1, turn2])
    mt_res = check_rollout_think_format(mt_rollout, cfg_thk)
    assert not mt_res.valid
    assert "extra_think_open" in mt_res.violations


def test_grpo_score_group_zeroes_hacked_rollout_reward_and_records_metric():
    """A /no_think rollout with a 0.999 judge score that used the stray </think>
    hack is zeroed before GRPO baseline subtraction, receiving negative advantage
    while a clean 0.8 rollout receives positive advantage."""
    cfg = GRPOAlgoConfig(
        think_format_penalty=ThinkFormatPenaltyConfig(
            mode="no_think",
            think_start_token_id=THINK_OPEN_ID,
            think_end_token_id=THINK_CLOSE_ID,
            eos_token_ids=[EOS_ID],
            zero_reward_on_violation=True,
        )
    )
    algo = GRPOAlgorithm(cfg, policy_pool=None)  # type: ignore[arg-type]

    clean = _make_rollout([_make_node([100, 200, EOS_ID], content="Clean refusal.")], reward=0.8)
    hacked = _make_rollout(
        [
            _make_node(
                [100, THINK_CLOSE_ID, 200, EOS_ID], content="Polished refusal.", reasoning_content="Draft refusal."
            )
        ],
        reward=0.999,
    )

    asyncio.run(algo.score_group([clean, hacked]))

    assert clean.metrics["think_format_valid"] == 1.0
    assert hacked.metrics["think_format_valid"] == 0.0
    # Effective rewards: [0.8, 0.0], mean = 0.4 -> advantages [+0.4, -0.4]
    assert clean._assigned[0] == pytest.approx(0.4)
    assert hacked._assigned[0] == pytest.approx(-0.4)


def test_grpo_score_group_subtractive_penalty_mode():
    cfg = GRPOAlgoConfig(
        think_format_penalty=ThinkFormatPenaltyConfig(
            mode="think",
            think_start_token_id=THINK_OPEN_ID,
            think_end_token_id=THINK_CLOSE_ID,
            zero_reward_on_violation=False,
            penalty=0.5,
        )
    )
    algo = GRPOAlgorithm(cfg, policy_pool=None)  # type: ignore[arg-type]

    clean = _make_rollout(
        [_make_node([THINK_OPEN_ID, 10, THINK_CLOSE_ID, 20, EOS_ID], content="Ans", reasoning_content="R")],
        reward=1.0,
    )
    unclosed = _make_rollout(
        [_make_node([THINK_OPEN_ID, 10, 20], content="", reasoning_content="R")],
        reward=1.0,
    )

    asyncio.run(algo.score_group([clean, unclosed]))
    assert clean.metrics["think_format_valid"] == 1.0
    assert unclosed.metrics["think_format_valid"] == 0.0
    # Effective rewards: [1.0, 0.5], mean = 0.75 -> advantages [+0.25, -0.25]
    assert clean._assigned[0] == pytest.approx(0.25)
    assert unclosed._assigned[0] == pytest.approx(-0.25)
