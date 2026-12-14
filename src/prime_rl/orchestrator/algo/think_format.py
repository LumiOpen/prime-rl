"""Universal ``<think>`` / ``</think>`` format guard for RL rollouts.

Validates every sampled assistant turn in a rollout against the environment's
expected reasoning mode (``"think"`` or ``"no_think"``), catching:

- Any ``<think>`` or ``</think>`` token (or non-empty ``reasoning_content``) in
  ``mode="no_think"`` — including the draft-``</think>``-polish reward hack
  where the model emits a stray ``</think>`` without an opening ``<think>``.
- Missing opening ``<think>`` (when ``prefill_think=False``), unclosed
  ``<think>`` (missing ``</think>``), extra/bonus ``<think>`` tags anywhere
  (nested or post-answer), extra ``</think>`` tags, ``<think>`` placed after
  non-whitespace content, reversed tag order (``</think>...<think>``), and
  empty visible answers after ``</think>``.
- Both special-token IDs (on sampled tokens, immune to reasoning-parser
  stripping) and literal ``<think>`` / ``</think>`` substrings in message text
  (catching split-BPE tag spoofing and supporting offline text audits).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from prime_rl.configs.algorithm import ThinkFormatPenaltyConfig
    from prime_rl.orchestrator.types import Rollout

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


@dataclass(frozen=True)
class ThinkFormatResult:
    """Outcome of validating a turn or full rollout."""

    valid: bool
    violations: tuple[str, ...] = ()


def check_think_format_tokens(
    sampled_token_ids: list[int],
    *,
    mode: Literal["think", "no_think"],
    think_start_token_id: int,
    think_end_token_id: int,
    prefill_think: bool = False,
    require_non_empty_answer: bool = True,
    eos_token_ids: set[int] | None = None,
) -> ThinkFormatResult:
    """Validate one assistant turn's sampled token IDs."""
    eos_set = eos_token_ids or set()
    violations: list[str] = []

    n_open = sampled_token_ids.count(think_start_token_id)
    n_close = sampled_token_ids.count(think_end_token_id)

    if mode == "no_think":
        if n_open > 0:
            violations.append("unexpected_think_open")
        if n_close > 0:
            violations.append("unexpected_think_close")
        if require_non_empty_answer:
            non_eos = [t for t in sampled_token_ids if t not in eos_set]
            if not non_eos:
                violations.append("empty_answer")
        return ThinkFormatResult(valid=not violations, violations=tuple(violations))

    # mode == "think"
    if prefill_think:
        if n_open > 0:
            violations.append("extra_think_open")
        if n_close == 0:
            violations.append("unclosed_think")
        elif n_close > 1:
            violations.append("extra_think_close")
        if require_non_empty_answer and n_close >= 1:
            close_pos = sampled_token_ids.index(think_end_token_id)
            tail = [t for t in sampled_token_ids[close_pos + 1 :] if t not in eos_set]
            if not tail:
                violations.append("empty_answer")
        return ThinkFormatResult(valid=not violations, violations=tuple(violations))

    # mode == "think", prefill_think == False: expect <think> at position 0, single </think> after it
    if n_open == 0:
        violations.append("missing_think_open")
    elif n_open > 1:
        violations.append("extra_think_open")

    if n_close == 0:
        violations.append("unclosed_think")
    elif n_close > 1:
        violations.append("extra_think_close")

    if n_open >= 1:
        open_pos = sampled_token_ids.index(think_start_token_id)
        if open_pos != 0:
            violations.append("think_not_at_start")
        if n_close >= 1:
            close_pos = sampled_token_ids.index(think_end_token_id)
            if close_pos < open_pos:
                violations.append("wrong_tag_order")
            elif require_non_empty_answer:
                tail = [t for t in sampled_token_ids[close_pos + 1 :] if t not in eos_set]
                if not tail:
                    violations.append("empty_answer")

    return ThinkFormatResult(valid=not violations, violations=tuple(violations))


def check_think_format_text(
    text: str,
    *,
    mode: Literal["think", "no_think"],
    prefill_think: bool = False,
    require_non_empty_answer: bool = True,
    reasoning_content: str | None = None,
) -> ThinkFormatResult:
    """Validate one assistant turn's raw text (and optional parsed ``reasoning_content``).

    When ``reasoning_content`` is provided (e.g. from a reasoning parser that
    already stripped the primary ``<think>...</think>`` block into
    ``reasoning_content`` and left the final answer in ``text``):
    - In ``no_think`` mode, any non-empty ``reasoning_content`` or any literal
      tag in either field is a violation.
    - In ``think`` mode, ``text`` (the post-think answer) must contain zero
      literal ``<think>`` / ``</think>`` tags, ``reasoning_content`` must
      contain zero nested ``<think>`` / ``</think>`` tags, and ``text.strip()``
      must be non-empty when ``require_non_empty_answer=True``.
    """
    violations: list[str] = []
    content = text or ""

    if mode == "no_think":
        if reasoning_content:
            violations.append("unexpected_reasoning")
        if THINK_OPEN in content or (reasoning_content and THINK_OPEN in reasoning_content):
            violations.append("unexpected_think_open")
        if THINK_CLOSE in content or (reasoning_content and THINK_CLOSE in reasoning_content):
            violations.append("unexpected_think_close")
        if require_non_empty_answer and not content.strip():
            violations.append("empty_answer")
        return ThinkFormatResult(valid=not violations, violations=tuple(violations))

    # mode == "think" with parser-separated reasoning_content
    if reasoning_content is not None:
        if THINK_OPEN in reasoning_content or THINK_OPEN in content:
            violations.append("extra_think_open")
        if THINK_CLOSE in reasoning_content or THINK_CLOSE in content:
            violations.append("extra_think_close")
        if require_non_empty_answer and not content.strip():
            violations.append("empty_answer")
        return ThinkFormatResult(valid=not violations, violations=tuple(violations))

    # mode == "think" on unparsed raw text
    n_open = content.count(THINK_OPEN)
    n_close = content.count(THINK_CLOSE)

    if prefill_think:
        if n_open > 0:
            violations.append("extra_think_open")
        if n_close == 0:
            violations.append("unclosed_think")
        elif n_close > 1:
            violations.append("extra_think_close")
        if require_non_empty_answer and n_close >= 1:
            close_pos = content.index(THINK_CLOSE)
            if not content[close_pos + len(THINK_CLOSE) :].strip():
                violations.append("empty_answer")
        return ThinkFormatResult(valid=not violations, violations=tuple(violations))

    if n_open == 0:
        violations.append("missing_think_open")
    elif n_open > 1:
        violations.append("extra_think_open")

    if n_close == 0:
        violations.append("unclosed_think")
    elif n_close > 1:
        violations.append("extra_think_close")

    if n_open >= 1:
        open_pos = content.index(THINK_OPEN)
        if content[:open_pos].strip():
            violations.append("think_not_at_start")
        if n_close >= 1:
            close_pos = content.index(THINK_CLOSE)
            if close_pos < open_pos:
                violations.append("wrong_tag_order")
            elif require_non_empty_answer:
                if not content[close_pos + len(THINK_CLOSE) :].strip():
                    violations.append("empty_answer")

    return ThinkFormatResult(valid=not violations, violations=tuple(violations))


def _node_sampled_tokens(node) -> list[int] | None:
    tids = getattr(node, "token_ids", None)
    mask = getattr(node, "mask", None)
    if tids is None or mask is None:
        return None
    return [t for t, m in zip(tids, mask) if m]


def _extract_message_fields(node) -> tuple[str, str | None]:
    msg = getattr(node, "message", None)
    if msg is None:
        return "", None
    if isinstance(msg, dict):
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content")
    else:
        content = getattr(msg, "content", None) or ""
        reasoning = getattr(msg, "reasoning_content", None)
    if not isinstance(content, str):
        content = str(content)
    if reasoning is not None and not isinstance(reasoning, str):
        reasoning = str(reasoning)
    return content, reasoning


def check_rollout_think_format(rollout: Rollout, config: ThinkFormatPenaltyConfig) -> ThinkFormatResult:
    """Validate every sampled assistant turn in a rollout against ``config``.

    Uses token-level validation whenever ``think_start_token_id`` and
    ``think_end_token_id`` are configured and sampled token IDs are present,
    paired with literal-tag checks on message text to catch split-BPE tag
    spoofing. Falls back to text-only validation when token IDs are unset.
    """
    use_tokens = config.think_start_token_id is not None and config.think_end_token_id is not None
    eos_set = set(config.eos_token_ids)
    all_violations: list[str] = []

    nodes = getattr(rollout, "nodes", None) or []
    sampled_nodes = [n for n in nodes if getattr(n, "sampled", False)]

    if sampled_nodes:
        for node in sampled_nodes:
            content, reasoning = _extract_message_fields(node)
            sampled_tokens = _node_sampled_tokens(node) if use_tokens else None

            if sampled_tokens is not None:
                assert config.think_start_token_id is not None and config.think_end_token_id is not None
                tok_res = check_think_format_tokens(
                    sampled_tokens,
                    mode=config.mode,
                    think_start_token_id=config.think_start_token_id,
                    think_end_token_id=config.think_end_token_id,
                    prefill_think=config.prefill_think,
                    require_non_empty_answer=config.require_non_empty_answer,
                    eos_token_ids=eos_set,
                )
                all_violations.extend(tok_res.violations)
                # Belt-and-suspenders literal check on visible content / reasoning_content
                # catches split-BPE literal "<think>" / "</think>" spoofing.
                if config.mode == "no_think":
                    if reasoning and "unexpected_reasoning" not in all_violations:
                        all_violations.append("unexpected_reasoning")
                    if THINK_OPEN in content and "unexpected_think_open" not in all_violations:
                        all_violations.append("unexpected_think_open")
                    if THINK_CLOSE in content and "unexpected_think_close" not in all_violations:
                        all_violations.append("unexpected_think_close")
                else:
                    # When a turn is unclosed (no </think>), reasoning parsers leave the
                    # original <think> inside `content`; only treat literal <think> in
                    # `content` as an extra tag if reasoning was already split out or
                    # multiple literal <think> tags appear.
                    max_allowed_open_in_content = 0 if (reasoning is not None or config.prefill_think) else 1
                    if (
                        content.count(THINK_OPEN) > max_allowed_open_in_content
                        and "extra_think_open" not in all_violations
                    ):
                        all_violations.append("extra_think_open")
                    max_allowed_close_in_content = 0 if reasoning is not None else 1
                    if (
                        content.count(THINK_CLOSE) > max_allowed_close_in_content
                        and "extra_think_close" not in all_violations
                    ):
                        all_violations.append("extra_think_close")
                    if reasoning and THINK_OPEN in reasoning and "extra_think_open" not in all_violations:
                        all_violations.append("extra_think_open")
                    if reasoning and THINK_CLOSE in reasoning and "extra_think_close" not in all_violations:
                        all_violations.append("extra_think_close")
                    if config.require_non_empty_answer and content == "" and not tok_res.violations:
                        # Token check passed (tokens existed after </think>) — verify not whitespace-only
                        all_violations.append("empty_answer")
            else:
                txt_res = check_think_format_text(
                    content,
                    mode=config.mode,
                    prefill_think=config.prefill_think,
                    require_non_empty_answer=config.require_non_empty_answer,
                    reasoning_content=reasoning,
                )
                all_violations.extend(txt_res.violations)
    elif use_tokens:
        # Fallback for branch-only synthetic rollouts (e.g. unit tests without nodes)
        assert config.think_start_token_id is not None and config.think_end_token_id is not None
        for branch in getattr(rollout, "branches", None) or []:
            sampled_tokens = [t for t, m in zip(branch.token_ids, branch.sampled_mask) if m]
            tok_res = check_think_format_tokens(
                sampled_tokens,
                mode=config.mode,
                think_start_token_id=config.think_start_token_id,
                think_end_token_id=config.think_end_token_id,
                prefill_think=config.prefill_think,
                require_non_empty_answer=config.require_non_empty_answer,
                eos_token_ids=eos_set,
            )
            all_violations.extend(tok_res.violations)

    # Deduplicate preserving order
    deduped = tuple(dict.fromkeys(all_violations))
    return ThinkFormatResult(valid=not deduped, violations=deduped)
