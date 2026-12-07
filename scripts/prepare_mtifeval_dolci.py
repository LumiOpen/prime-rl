"""
Synthesise multi-turn IFEval datasets from the Dolci EN and FI sources.

Each row in the output carries the original user question (with round-1 constraints
already baked in) and a JSON answer blob that describes 2–3 rounds of constraints:

  answer = JSON-serialised list of dicts, one per round:
    round 0 (original):  {"instruction_id": [...], "kwargs": [...]}
    round 1+ (synthetic): {"instruction_id": [...], "kwargs": [...],
                           "turn_instruction": "<natural-language revision request>"}

The env reads this structure to inject revision prompts after each model response.

Usage
-----
  python scripts/prepare_mtifeval_dolci.py           # both EN and FI
  python scripts/prepare_mtifeval_dolci.py --en-only
  python scripts/prepare_mtifeval_dolci.py --fi-only
  python scripts/prepare_mtifeval_dolci.py --seed 123 --round3-prob 0.3 --max-samples 5000
"""

import argparse
import ast
import json
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# "Safe" instruction IDs: format/length constraints a model can satisfy when
# rewriting a free-text response.  Excluded: json_format, constrained_response,
# copy/span constraints (need specific source text), language override,
# combination:*, first/last-word (finicky), palindrome, bigram, counting.
# ---------------------------------------------------------------------------
SAFE_EN_IDS = [
    "length_constraints:number_sentences",
    "length_constraints:number_words",
    "length_constraints:number_paragraphs",
    "detectable_format:number_bullet_lists",
    "detectable_format:number_highlighted_sections",
    "detectable_format:multiple_sections",
    "detectable_format:title",
    "startend:end_checker",
    "startend:quotation",
    "change_case:english_capital",
    "change_case:english_lowercase",
    "change_case:capital_word_frequency",
    "punctuation:no_comma",
    "detectable_content:postscript",
    "keywords:forbidden_words",
    "paragraphs:paragraphs",
]

# FI counterparts from dolci_ifeval_env.IFEvalG_fi.instructions_registry_fi.
# Same IDs — the FI registry reuses identical keys but with Finnish-aware checkers.
SAFE_FI_IDS = SAFE_EN_IDS  # keys are identical across EN/FI registries


def _load_instruction_dict(language: str):
    """Return (INSTRUCTION_DICT, INSTRUCTION_CONFLICTS) for the requested language.

    The FI registry only ships INSTRUCTION_DICT; INSTRUCTION_CONFLICTS is shared
    with the EN registry because the instruction IDs are identical across both.
    """
    from ifeval_env.IFEvalG.instructions_registry import INSTRUCTION_CONFLICTS
    if language == "en":
        from ifeval_env.IFEvalG.instructions_registry import INSTRUCTION_DICT
    else:
        from dolci_ifeval_env.IFEvalG_fi.instructions_registry_fi import INSTRUCTION_DICT
    return INSTRUCTION_DICT, INSTRUCTION_CONFLICTS


def _sample_instruction(iid: str, instruction_dict: dict) -> tuple[str, dict] | None:
    """
    Instantiate instruction *iid* with random internal kwargs and return
    (iid, kwargs_dict).  Returns None if the instruction raises during setup
    (a few checkers can fail on degenerate random values).
    """
    cls = instruction_dict.get(iid)
    if cls is None:
        return None
    try:
        inst = cls(iid)
        inst.build_description()          # randomises internals
        args = inst.get_instruction_args()
        if args is None:
            args = {}
        args = {k: v for k, v in args.items() if v is not None}
        return iid, args
    except Exception:
        return None


def _sample_round(
    existing_ids: set[str],
    safe_ids: list[str],
    instruction_dict: dict,
    conflicts: dict,
    n: int = 1,
    rng: random.Random | None = None,
) -> list[tuple[str, dict]]:
    """
    Sample *n* non-conflicting instructions from *safe_ids* that do not
    conflict with any id in *existing_ids*.  Returns a list of (iid, kwargs).
    """
    if rng is None:
        rng = random.Random()
    candidates = [iid for iid in safe_ids if iid in instruction_dict]
    # filter out anything conflicting with already-chosen ids
    blocked: set[str] = set()
    for eid in existing_ids:
        blocked.update(conflicts.get(eid, {eid}))
    candidates = [c for c in candidates if c not in blocked]
    rng.shuffle(candidates)
    chosen: list[tuple[str, dict]] = []
    chosen_ids: set[str] = set()
    for cid in candidates:
        if len(chosen) >= n:
            break
        # skip if conflicts with any already-chosen candidate
        conflict_set = conflicts.get(cid, {cid})
        if chosen_ids & conflict_set:
            continue
        result = _sample_instruction(cid, instruction_dict)
        if result is None:
            continue
        chosen.append(result)
        chosen_ids.add(cid)
    return chosen


def _build_turn_instruction(pairs: list[tuple[str, dict]], instruction_dict: dict) -> str:
    """
    Build a natural-language revision request from (iid, kwargs) pairs.
    Uses build_description() to get the per-constraint wording.
    """
    descriptions = []
    for iid, kwargs in pairs:
        cls = instruction_dict.get(iid)
        if cls is None:
            continue
        try:
            inst = cls(iid)
            desc = inst.build_description(**kwargs)
            descriptions.append(desc)
        except Exception:
            pass
    if not descriptions:
        return ""
    if len(descriptions) == 1:
        return f"Please revise your response to also follow this constraint: {descriptions[0]}"
    bullet_list = "\n".join(f"- {d}" for d in descriptions)
    return f"Please revise your response to also follow these constraints:\n{bullet_list}"


def _parse_ground_truth(raw) -> dict | None:
    """Parse a Dolci ground_truth cell into a single constraint dict."""
    try:
        if isinstance(raw, str):
            parsed = ast.literal_eval(raw)
        else:
            parsed = raw
        if isinstance(parsed, list):
            parsed = parsed[0]
        if isinstance(parsed, str):
            try:
                parsed = json.loads(parsed)
            except json.JSONDecodeError:
                parsed = ast.literal_eval(parsed)
            if isinstance(parsed, list):
                parsed = parsed[0]
        if not isinstance(parsed, dict):
            return None
        if "instruction_id" not in parsed or "kwargs" not in parsed:
            return None
        return parsed
    except Exception:
        return None


def _build_mt_answer(
    round0_dict: dict,
    extra_rounds: list[list[tuple[str, dict]]],
    instruction_dict: dict,
) -> str:
    """
    Build the JSON answer string for a multi-turn row.
    round0_dict: original constraint dict (instruction_id, kwargs)
    extra_rounds: list of [(iid, kwargs), ...] for each additional round
    """
    rounds: list[dict] = [round0_dict]
    for pairs in extra_rounds:
        if not pairs:
            continue
        iids = [p[0] for p in pairs]
        kw_list = [p[1] for p in pairs]
        turn_instr = _build_turn_instruction(pairs, instruction_dict)
        rounds.append(
            {
                "instruction_id": iids,
                "kwargs": kw_list,
                "turn_instruction": turn_instr,
            }
        )
    return json.dumps(rounds)


# ---------------------------------------------------------------------------
# Dataset builders
# ---------------------------------------------------------------------------

def build_en_dataset(
    source_path: str,
    output_dir: str,
    seed: int,
    round3_prob: float,
    max_samples: int,
):
    from datasets import load_dataset, Dataset

    instruction_dict, conflicts = _load_instruction_dict("en")
    rng = random.Random(seed)

    print(f"Loading EN Dolci dataset from {source_path} ...")
    ds = load_dataset(source_path, split="train")
    ds = ds.filter(lambda row: row["dataset"] == ["ifeval"])
    print(f"  {len(ds)} ifeval rows")

    if max_samples > 0 and len(ds) > max_samples:
        indices = list(range(len(ds)))
        rng_sel = random.Random(seed + 1)
        rng_sel.shuffle(indices)
        ds = ds.select(sorted(indices[:max_samples]))
        print(f"  Subsampled to {len(ds)} rows")

    rows = []
    skipped = 0
    for row in ds:
        prompt_text = row.get("prompt", "")
        if prompt_text.startswith("user: "):
            prompt_text = prompt_text[len("user: "):]

        round0 = _parse_ground_truth(row.get("ground_truth"))
        if round0 is None:
            skipped += 1
            continue

        existing_ids = set(round0.get("instruction_id", []))

        # Round 2 (always): 1–2 constraints
        n2 = rng.choice([1, 1, 2])
        round2_pairs = _sample_round(existing_ids, SAFE_EN_IDS, instruction_dict, conflicts, n2, rng)
        if not round2_pairs:
            skipped += 1
            continue

        extra_rounds = [round2_pairs]
        all_ids = existing_ids | {p[0] for p in round2_pairs}

        # Round 3 (optional): 1 constraint
        if rng.random() < round3_prob:
            round3_pairs = _sample_round(all_ids, SAFE_EN_IDS, instruction_dict, conflicts, 1, rng)
            if round3_pairs:
                extra_rounds.append(round3_pairs)

        answer_str = _build_mt_answer(round0, extra_rounds, instruction_dict)
        rows.append(
            {
                "prompt": json.dumps([{"role": "user", "content": prompt_text}]),
                "answer": answer_str,
            }
        )

    print(f"  Built {len(rows)} rows, skipped {skipped}")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result_ds = Dataset.from_list(rows)
    result_ds.save_to_disk(str(out))
    # Also save a JSONL for easy inspection
    jsonl_path = out / "data.jsonl"
    with open(jsonl_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"  Saved to {out}")


def build_fi_dataset(
    source_path: str,
    output_dir: str,
    seed: int,
    round3_prob: float,
    max_samples: int,
):
    from datasets import load_dataset, Dataset

    instruction_dict, conflicts = _load_instruction_dict("fi")
    rng = random.Random(seed)

    print(f"Loading FI dataset from {source_path} ...")
    if source_path.endswith(".jsonl") or source_path.endswith(".json"):
        ds = load_dataset("json", data_files=source_path, split="train")
    else:
        ds = load_dataset(source_path, split="train")
    print(f"  {len(ds)} rows")

    if max_samples > 0 and len(ds) > max_samples:
        indices = list(range(len(ds)))
        rng_sel = random.Random(seed + 1)
        rng_sel.shuffle(indices)
        ds = ds.select(sorted(indices[:max_samples]))
        print(f"  Subsampled to {len(ds)} rows")

    rows = []
    skipped = 0
    for row in ds:
        # fi_dataset uses fi_question as the Finnish prompt text
        prompt_text = row.get("fi_question") or row.get("prompt", "")
        if prompt_text.startswith("user: "):
            prompt_text = prompt_text[len("user: "):]

        round0 = _parse_ground_truth(row.get("ground_truth"))
        if round0 is None:
            skipped += 1
            continue

        existing_ids = set(round0.get("instruction_id", []))

        n2 = rng.choice([1, 1, 2])
        round2_pairs = _sample_round(existing_ids, SAFE_FI_IDS, instruction_dict, conflicts, n2, rng)
        if not round2_pairs:
            skipped += 1
            continue

        extra_rounds = [round2_pairs]
        all_ids = existing_ids | {p[0] for p in round2_pairs}

        if rng.random() < round3_prob:
            round3_pairs = _sample_round(all_ids, SAFE_FI_IDS, instruction_dict, conflicts, 1, rng)
            if round3_pairs:
                extra_rounds.append(round3_pairs)

        answer_str = _build_mt_answer(round0, extra_rounds, instruction_dict)
        rows.append(
            {
                "prompt": json.dumps([{"role": "user", "content": prompt_text}]),
                "answer": answer_str,
            }
        )

    print(f"  Built {len(rows)} rows, skipped {skipped}")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result_ds = Dataset.from_list(rows)
    result_ds.save_to_disk(str(out))
    jsonl_path = out / "data.jsonl"
    with open(jsonl_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"  Saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--en-only", action="store_true")
    parser.add_argument("--fi-only", action="store_true")
    parser.add_argument(
        "--en-source",
        default="/shared_silo/scratch/datasets/RL/Dolci-Think-RL-7B",
    )
    parser.add_argument(
        "--fi-source",
        default="/shared_silo/scratch/datasets/RL/ifeval-fi/fi_dataset.jsonl",
    )
    parser.add_argument(
        "--en-output",
        default="/shared_silo/scratch/datasets/RL/mtifeval-en",
    )
    parser.add_argument(
        "--fi-output",
        default="/shared_silo/scratch/datasets/RL/mtifeval-fi",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--round3-prob",
        type=float,
        default=0.3,
        help="Probability of adding a 3rd constraint round (default 0.3)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=-1,
        help="Cap dataset size for quick testing (-1 = no cap)",
    )
    args = parser.parse_args()

    if not args.fi_only:
        build_en_dataset(
            args.en_source,
            args.en_output,
            args.seed,
            args.round3_prob,
            args.max_samples,
        )

    if not args.en_only:
        build_fi_dataset(
            args.fi_source,
            args.fi_output,
            args.seed,
            args.round3_prob,
            args.max_samples,
        )


if __name__ == "__main__":
    main()
