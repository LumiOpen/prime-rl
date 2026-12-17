"""
Multi-turn IFEval environment (English).

Conversation flow
-----------------
Turn 1  — user presents the original question (round-1 constraints already
           baked into the question text, as in the single-turn env).
          → model writes a response.
Turn 2  — env injects a revision request with new (round-2) constraints.
          → model revises the response.
Turn 3  — (if the row has 3 rounds) env injects a second revision request.
          → model revises again.

The final reward is the fraction of *all* accumulated constraints (from every
round) that the last assistant message satisfies.  This pushes the model to
produce a response that remains correct after each round of editing.

Dataset format (answer field)
------------------------------
JSON-serialised list of dicts, one per round:

  round 0 (original):
    {"instruction_id": [...], "kwargs": [...]}

  rounds 1+ (synthetic):
    {"instruction_id": [...], "kwargs": [...],
     "turn_instruction": "<natural-language revision request>"}

The env reads `turn_instruction` from rounds 1+ and injects it as a user
message after the preceding model response.
"""

import ast
import json
import logging
import random

import verifiers as vf
from datasets import Dataset
from ifeval_env.env import SYSTEM_PROMPT, is_unterminated
from ifeval_env.IFEvalG.instructions_registry import INSTRUCTION_DICT
from language_reward import (
    apply_language_reward,
    language_score,
    resolve_language_reward,
    select_text,
)
from verifiers.types import Messages, State

from dolci_ifeval_env.utils import require_ifeval_tokenizers, strip_think_blocks

logger = logging.getLogger("verifiers.v1")
_LOG_SAMPLE_RATE = 0.01


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _parse_mt_answer(answer_str: str) -> list[dict]:
    """Parse the JSON answer field into a list of per-round constraint dicts."""
    try:
        rounds = json.loads(answer_str)
    except json.JSONDecodeError:
        try:
            rounds = ast.literal_eval(answer_str)
        except (ValueError, SyntaxError):
            return []
    if not isinstance(rounds, list):
        return []
    return rounds


def _check_all_rounds(response: str, rounds: list[dict]) -> float:
    """Return the fraction of constraints from all rounds satisfied by *response*."""
    answer_text = strip_think_blocks(response)
    if not answer_text:
        return 0.0

    total = 0
    satisfied = 0
    for round_dict in rounds:
        instruction_keys = round_dict.get("instruction_id", [])
        args_list = round_dict.get("kwargs", [])
        for iid, args in zip(instruction_keys, args_list):
            if args is None:
                args = {}
            args = {k: v for k, v in args.items() if v is not None}
            try:
                instance = INSTRUCTION_DICT[iid](iid)
                instance.build_description(**args)
                satisfied += 1.0 if instance.check_following(answer_text) else 0.0
            except Exception:
                pass
            total += 1

    return satisfied / total if total else 0.0


def _to_verifiers_format(ds: Dataset) -> Dataset:
    """Convert prompt/answer columns: deserialise prompt JSON if stored as string."""

    def _convert(row: dict) -> dict:
        prompt = row.get("prompt")
        if isinstance(prompt, str):
            try:
                prompt = json.loads(prompt)
            except (json.JSONDecodeError, TypeError):
                prompt = [{"role": "user", "content": prompt}]
        return {"prompt": prompt, "answer": row.get("answer", "")}

    return ds.map(_convert, remove_columns=ds.column_names)


# ---------------------------------------------------------------------------
# Multi-turn env class
# ---------------------------------------------------------------------------

class MTIFEvalEnv(vf.MultiTurnEnv):
    """Multi-turn IFEval environment.

    Injects revision prompts after each model response, one per extra constraint
    round stored in the dataset answer field.  Rewards the final response against
    all accumulated constraints.
    """

    def __init__(
        self,
        reasoning_model: bool = True,
        language_reward_weight: float = 0.0,
        language_reward_scope: str | None = None,
        **kwargs,
    ):
        super().__init__(max_turns=3, **kwargs)
        self.reasoning_model = reasoning_model
        self.language_reward_weight = language_reward_weight
        self.language_reward_scope = language_reward_scope

    async def setup_state(self, state: State) -> None:
        rounds = _parse_mt_answer(state.get("answer", ""))
        state["mt_rounds"] = rounds  # cache parsed rounds in state

    async def env_response(self, messages: Messages, state: State, **kwargs) -> Messages:
        """Return the revision-request message for the next round, or stop."""
        rounds: list[dict] = state.get("mt_rounds", [])
        # Number of model turns completed so far = trajectory length
        turn_idx = len(state["trajectory"])  # 1 after first model reply, etc.

        # turn_idx == round index for the *next* revision (round 0 was turn 0)
        if turn_idx >= len(rounds):
            # No more rounds — signal end via final_env_response
            state["final_env_response"] = []
            return []

        turn_instruction = rounds[turn_idx].get("turn_instruction", "")
        if not turn_instruction:
            state["final_env_response"] = []
            return []

        return [{"role": "user", "content": turn_instruction}]


# ---------------------------------------------------------------------------
# Reward function (registered on the rubric, accessed via state)
# ---------------------------------------------------------------------------

def _make_reward_func(reasoning_model: bool, language_reward_weight: float, language_reward_scope):
    def mtifeval_reward_func(
        completion: list[dict], answer: str, state: dict | None = None, **kwargs
    ) -> float:
        # Find last assistant message in the multi-turn completion
        assistant_messages = [m for m in completion if m.get("role") == "assistant"]
        if not assistant_messages:
            return 0.0
        last_message = assistant_messages[-1]
        if is_unterminated(last_message, state, reasoning_model):
            return 0.0

        response = last_message.get("content", "")
        rounds = _parse_mt_answer(answer)
        if not rounds:
            return 0.0

        score = _check_all_rounds(response, rounds)

        if random.random() < _LOG_SAMPLE_RATE:
            prompt = kwargs.get("prompt", [])
            prompt_text = prompt[-1].get("content", "") if prompt else ""
            n_rounds = len(rounds)
            logger.info(
                f"MTIFEval (en) sample — {n_rounds} rounds\n"
                f"  prompt ({len(prompt_text)} chars): {prompt_text[:200]!r}\n"
                f"  final response ({len(response)} chars): {response[:300]!r}\n"
                f"  score: {score:.4f}"
            )

        prompt = kwargs.get("prompt", [])
        question = prompt[-1].get("content", "") if prompt else ""
        text = select_text(language_reward_scope, strip_think_blocks(response), response)
        return apply_language_reward(score, question, text, language_reward_weight, state)

    return mtifeval_reward_func


# ---------------------------------------------------------------------------
# load_environment entry point
# ---------------------------------------------------------------------------

def load_environment(
    dataset_name: str,
    num_train_examples: int = -1,
    num_eval_examples: int = -1,
    system_prompt: str | None = SYSTEM_PROMPT,
    reasoning_model: bool = True,
    language_reward_weight: float = 0.0,
    language_reward_scope: str | None = None,
    **kwargs,
) -> vf.Environment:
    """Build and return the multi-turn Dolci IFEval environment (English).

    Args:
        dataset_name: Path to the mtifeval-en dataset produced by
            scripts/prepare_mtifeval_dolci.py.
        num_train_examples: Subset size for training (-1 = full).
        num_eval_examples: Subset size for eval (-1 = full).
        system_prompt: System message prepended to every prompt.
            Pass None or "" to disable.
        reasoning_model: Whether the policy emits <think> blocks.
        language_reward_weight: Language-consistency reward weight.
        language_reward_scope: Scope for language detection
            ("answer" or "full").
        **kwargs: Forwarded to MTIFEvalEnv.
    """
    require_ifeval_tokenizers()
    system_prompt = system_prompt or None
    language_reward_scope = resolve_language_reward(language_reward_weight, language_reward_scope)

    def _load_raw() -> Dataset:
        import os
        from datasets import load_dataset, load_from_disk

        if os.path.exists(os.path.join(dataset_name, "dataset_state.json")) or os.path.exists(
            os.path.join(dataset_name, "dataset_dict.json")
        ):
            return load_from_disk(dataset_name)
        if dataset_name.endswith(".jsonl") or dataset_name.endswith(".json"):
            return load_dataset("json", data_files=dataset_name, split="train")
        if os.path.isdir(dataset_name):
            return load_from_disk(dataset_name)
        return load_dataset(dataset_name, split="train")

    def build_dataset() -> Dataset:
        ds = _load_raw()
        if num_train_examples != -1:
            ds = ds.select(range(num_train_examples))
        return _to_verifiers_format(ds)

    def build_eval_dataset() -> Dataset:
        ds = _load_raw()
        if num_eval_examples != -1:
            ds = ds.select(range(num_eval_examples))
        return _to_verifiers_format(ds)

    reward_func = _make_reward_func(reasoning_model, language_reward_weight, language_reward_scope)
    rubric = vf.Rubric(funcs=[reward_func])
    rubric.add_metric(language_score)

    return MTIFEvalEnv(
        dataset=build_dataset,
        eval_dataset=build_eval_dataset,
        system_prompt=system_prompt,
        rubric=rubric,
        reasoning_model=reasoning_model,
        language_reward_weight=language_reward_weight,
        language_reward_scope=language_reward_scope,
        **kwargs,
    )
