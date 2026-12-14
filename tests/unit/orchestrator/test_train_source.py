import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from prime_rl.configs.orchestrator import CheckpointConfig, OrchestratorConfig
from prime_rl.orchestrator.ckpt import CheckpointManager
from prime_rl.orchestrator.train_source import (
    TrainSource,
    extract_seen_tasks_from_traces,
    load_exclude_tasks,
)
from prime_rl.orchestrator.types import Progress


def _make_env(
    name: str, num_tasks: int | None, *, ratio: float = 1.0, group_size: int = 8, group_scoring: bool = False
):
    return SimpleNamespace(
        name=name,
        num_tasks=num_tasks,
        requires_group_scoring=group_scoring,
        config=SimpleNamespace(ratio=ratio, group_size=group_size),
    )


def test_train_source_state_dict_exact_resume_no_replay():
    """Saving and restoring TrainSource state produces the exact same sequence
    as an uninterrupted run, with zero replayed prompts within an epoch."""
    envs_full = [_make_env("math", 50, ratio=0.6), _make_env("safety", 30, ratio=0.4)]
    envs_resumed = [_make_env("math", 50, ratio=0.6), _make_env("safety", 30, ratio=0.4)]

    full = TrainSource(envs_full, seed=123)
    first_half = [full.next_example(16) for _ in range(35)]
    state = full.state_dict()
    expected_second_half = [full.next_example(16) for _ in range(60)]

    # Resume into a brand-new TrainSource with a different initial seed
    resumed = TrainSource(envs_resumed, seed=999)
    resumed.load_state_dict(state)
    actual_second_half = [resumed.next_example(16) for _ in range(60)]

    assert actual_second_half == expected_second_half

    # Within the first 30 pulls of 'safety' across the split, all 30 indices are distinct
    safety_all = [ex["task_idx"] for ex in first_half + actual_second_half if ex["env_name"] == "safety"]
    assert len(set(safety_all[:30])) == 30


def test_train_source_infinite_env_resume():
    envs_a = [_make_env("inf", None, ratio=1.0)]
    envs_b = [_make_env("inf", None, ratio=1.0)]

    src_a = TrainSource(envs_a, seed=7)
    first = [src_a.next_example(8)["task_idx"] for _ in range(10)]
    assert first == list(range(10))

    state = src_a.state_dict()
    src_b = TrainSource(envs_b, seed=7)
    src_b.load_state_dict(state)
    second = [src_b.next_example(8)["task_idx"] for _ in range(10)]
    assert second == list(range(10, 20))


def test_train_source_exclude_tasks_unseen_first_then_full_pool():
    """Excluded tasks are omitted from epoch 0 so unseen prompts are served first;
    once unseen prompts are exhausted, epoch 1 reshuffles the full pool."""
    envs = [_make_env("safety", 20, ratio=1.0)]
    excluded = {"safety": set(range(0, 15))}  # 15 seen, 5 unseen (15..19)

    src = TrainSource(envs, seed=42, exclude_tasks=excluded)
    epoch0 = [src.next_example(8)["task_idx"] for _ in range(5)]
    assert set(epoch0) == {15, 16, 17, 18, 19}
    assert src.epochs["safety"] == 0

    # Next pull triggers epoch 1 over all 20 tasks
    epoch1 = [src.next_example(8)["task_idx"] for _ in range(20)]
    assert src.epochs["safety"] == 1
    assert set(epoch1) == set(range(20))


def test_train_source_exclude_all_tasks_falls_back_to_full_pool():
    envs = [_make_env("tiny", 5, ratio=1.0)]
    src = TrainSource(envs, seed=42, exclude_tasks={"tiny": set(range(5))})
    pulled = [src.next_example(8)["task_idx"] for _ in range(5)]
    assert set(pulled) == set(range(5))


def test_train_source_exclude_infinite_env_advances_cursor():
    envs = [_make_env("inf", None, ratio=1.0)]
    src = TrainSource(envs, seed=42, exclude_tasks={"inf": {0, 1, 2, 10}})
    pulled = [src.next_example(8)["task_idx"] for _ in range(3)]
    assert pulled == [11, 12, 13]


def test_train_source_load_state_handles_added_removed_and_resized_envs():
    """Checkpoint resume tolerates config changes: removed envs are ignored,
    newly added envs keep their fresh shuffle, and resized envs re-initialize."""
    old_envs = [_make_env("kept", 20), _make_env("removed", 10), _make_env("resized", 10)]
    src_old = TrainSource(old_envs, seed=42)
    for _ in range(12):
        src_old.next_example(8)
    state = src_old.state_dict()
    kept_cursor_before = src_old.cursors["kept"]

    new_envs = [_make_env("kept", 20), _make_env("resized", 25), _make_env("added", 15)]
    src_new = TrainSource(new_envs, seed=99)
    src_new.load_state_dict(state)

    assert src_new.cursors["kept"] == kept_cursor_before
    assert src_new.cursors["resized"] == 0
    assert len(src_new.examples["resized"]) == 25
    assert src_new.cursors["added"] == 0
    assert len(src_new.examples["added"]) == 15


def test_checkpoint_manager_roundtrip_and_legacy_compat(tmp_path: Path):
    ckpt_cfg = CheckpointConfig(interval=10)
    mgr = CheckpointManager(tmp_path, ckpt_cfg)

    envs = [_make_env("a", 30, ratio=0.5), _make_env("b", 40, ratio=0.5)]
    src = TrainSource(envs, seed=77)
    for _ in range(25):
        src.next_example(8)

    progress = Progress(step=10, total_tokens=12345, total_samples=512, total_problems=64)
    mgr.save(progress, step=10, train_source_state=src.state_dict())

    restored_progress = Progress()
    restored_state = mgr.load(restored_progress, step=10)
    assert restored_progress == progress
    assert restored_state is not None

    src2 = TrainSource(envs, seed=1)
    src2.load_state_dict(restored_state)
    assert [src.next_example(8) for _ in range(20)] == [src2.next_example(8) for _ in range(20)]

    # Legacy checkpoint without train_source key still loads cleanly
    legacy_path = mgr.get_ckpt_path(20)
    legacy_path.mkdir(parents=True, exist_ok=True)
    torch.save({"progress": Progress(step=20, total_tokens=999)}, legacy_path / "progress.pt")
    legacy_prog = Progress()
    assert mgr.load(legacy_prog, step=20) is None
    assert legacy_prog.step == 20

    # skip_progress=True skips both progress and train_source restoration
    skip_mgr = CheckpointManager(tmp_path, CheckpointConfig(interval=10, skip_progress=True))
    untouched = Progress(step=1)
    assert skip_mgr.load(untouched, step=10) is None
    assert untouched.step == 1


def test_load_exclude_tasks_and_extract_seen_from_traces(tmp_path: Path):
    rollouts_dir = tmp_path / "rollouts"
    for step, records in [
        (
            1,
            [
                {"info": {"env_name": "safety"}, "task": {"data": {"idx": 5}}},
                {"info": {"env_name": "safety"}, "task": {"data": {"idx": 5}}},  # duplicate rollout in group
                {"info": {"env_name": "math"}, "task": {"data": {"idx": 12}}},
            ],
        ),
        (
            2,
            [
                {"info": {"env_name": "safety"}, "task": {"data": {"idx": 2}}},
                {"info": {"env_name": "math"}, "task": {"data": {"idx": 99}}},
            ],
        ),
    ]:
        trace_path = rollouts_dir / f"step_{step}" / "train" / "effective" / "traces.jsonl"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text("\n".join(json.dumps(r) for r in records) + "\n")

    seen_step1 = extract_seen_tasks_from_traces([rollouts_dir], max_step=1)
    assert seen_step1 == {"math": [12], "safety": [5]}

    seen_all = extract_seen_tasks_from_traces([rollouts_dir])
    assert seen_all == {"math": [12, 99], "safety": [2, 5]}

    out_json = tmp_path / "exclude.json"
    out_json.write_text(json.dumps(seen_all))
    loaded = load_exclude_tasks(out_json)
    assert loaded == {"math": {12, 99}, "safety": {2, 5}}

    with pytest.raises(ValueError):
        bad = tmp_path / "bad.json"
        bad.write_text("[1, 2, 3]")
        load_exclude_tasks(bad)


def test_orchestrator_config_seed_and_exclude_tasks_path(tmp_path: Path):
    excl = tmp_path / "exclude.json"
    cfg = OrchestratorConfig(batch_size=8, seed=1337, exclude_tasks_path=excl)
    assert cfg.seed == 1337
    assert cfg.exclude_tasks_path == excl
