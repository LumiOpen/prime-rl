"""TrainSource: weighted round-robin across train envs, infinite pull.

Weights are each env's configured ``ratio`` (default 1, i.e. equal weight
per env). A finite env serves a shuffled task-index table, reshuffled on
cursor exhaustion; an infinite env (``num_tasks is None``) streams a
monotonic ``task_idx`` — the server generates tasks on demand, so every
pull is a fresh task and there are no epochs to shuffle.

``state_dict()`` / ``load_state_dict()`` persist the RNG state, per-env
shuffled task orders, cursors, and epoch counters so checkpoint resumes
continue without replaying already-sampled prompts. ``exclude_tasks``
supports excluding task indices from the first epoch when restarting a
new run from a weight-only checkpoint."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from prime_rl.orchestrator.envs import TrainEnvs

TRAIN_SOURCE_STATE_VERSION = 1


def load_exclude_tasks(path: Path) -> dict[str, set[int]]:
    """Load an ``env_name -> [task_idx, ...]`` JSON file into per-env sets."""
    with open(path) as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"exclude_tasks_path {path} must contain a JSON object mapping env_name -> list[int]")
    out: dict[str, set[int]] = {}
    for env_name, indices in raw.items():
        if not isinstance(env_name, str) or not isinstance(indices, list):
            raise ValueError(f"Invalid exclude_tasks entry for {env_name!r}: expected list of int task indices")
        out[env_name] = {int(i) for i in indices}
    return out


def validate_exclude_tasks(path: Path) -> dict[str, set[int]]:
    """Validate a bound input with actionable preparation/preflight context."""
    try:
        return load_exclude_tasks(path)
    except (OSError, ValueError, TypeError) as error:
        raise ValueError(
            f"Invalid exclude_tasks_path {path}: expected one JSON object mapping environment names "
            f"to lists of task indices; use {{}} for no exclusions. {type(error).__name__}: {error}"
        ) from error


def extract_seen_tasks_from_traces(
    rollout_dirs: list[Path],
    *,
    max_step: int | None = None,
    subset: str = "effective",
) -> dict[str, list[int]]:
    """Extract sorted unique ``task_idx`` values per ``env_name`` from saved
    orchestrator rollout trace directories (``step_N/train/<subset>/traces.jsonl``).

    Useful for building an ``exclude_tasks_path`` JSON file when starting a new
    run from a weight-only checkpoint without repeating previously seen prompts.
    """
    seen: dict[str, set[int]] = {}
    for base_dir in rollout_dirs:
        if not base_dir.exists():
            continue
        for step_dir in sorted(base_dir.glob("step_*")):
            try:
                step_num = int(step_dir.name.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            if max_step is not None and step_num > max_step:
                continue
            trace_file = step_dir / "train" / subset / "traces.jsonl"
            if not trace_file.exists():
                continue
            with open(trace_file) as f:
                for line in f:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    info = record.get("info") or {}
                    env_name = info.get("env_name")
                    task_data = (record.get("task") or {}).get("data") or {}
                    task_idx = task_data.get("idx")
                    if isinstance(env_name, str) and isinstance(task_idx, int):
                        seen.setdefault(env_name, set()).add(task_idx)
    return {env_name: sorted(indices) for env_name, indices in sorted(seen.items())}


class TrainSource:
    """``next_example(available_permits)`` picks a weighted-RR env and
    returns its next example (or ``None`` when the env's per-call permit
    cost doesn't fit — the dispatch loop retries when permits free up).
    Returned dicts carry ``env_name`` + ``task_idx``."""

    def __init__(
        self,
        train_envs: TrainEnvs,
        *,
        seed: int | None,
        exclude_tasks: dict[str, set[int]] | None = None,
    ) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.envs = list(train_envs)
        if not self.envs:
            raise ValueError("TrainSource needs at least one train env")

        excluded_map = exclude_tasks or {}

        # A finite env's shuffled index table; ``None`` for an infinite env,
        # whose cursor alone is the (monotonic) task_idx stream.
        self.num_tasks: dict[str, int | None] = {}
        self.examples: dict[str, list[dict] | None] = {}
        self.cursors: dict[str, int] = {}
        self.epochs: dict[str, int] = {}
        # Group-scoring envs reserve ``group_size`` permits up front;
        # per-rollout envs need 1
        self.env_costs: dict[str, int] = {}
        for env in self.envs:
            self.num_tasks[env.name] = env.num_tasks
            self.epochs[env.name] = 0
            excluded = excluded_map.get(env.name, set())

            # The orchestrator never loads the env: sample over the task-index
            # range the server reported via info() (num_tasks; None = infinite).
            if env.num_tasks is None:
                self.examples[env.name] = None
                self.cursors[env.name] = (max(excluded) + 1) if excluded else 0
            else:
                valid_excluded = {i for i in excluded if 0 <= i < env.num_tasks}
                remaining = [i for i in range(env.num_tasks) if i not in valid_excluded]
                if not remaining and env.num_tasks > 0:
                    get_logger().warning(
                        f"TrainSource: all {env.num_tasks} tasks in env '{env.name}' were excluded; "
                        "falling back to shuffling the full task pool."
                    )
                    remaining = list(range(env.num_tasks))
                elif valid_excluded:
                    get_logger().info(
                        f"TrainSource: excluding {len(valid_excluded)}/{env.num_tasks} seen tasks "
                        f"from epoch 0 of env '{env.name}' ({len(remaining)} unseen remaining)."
                    )
                rows: list[dict] = [{"task_idx": i, "env_name": env.name} for i in remaining]
                self.rng.shuffle(rows)
                self.examples[env.name] = rows
                self.cursors[env.name] = 0
            self.env_costs[env.name] = env.config.group_size if env.requires_group_scoring else 1

        self.env_names = [e.name for e in self.envs]
        self.weights: list[float] = [float(e.config.ratio) for e in self.envs]

    def state_dict(self) -> dict[str, Any]:
        """Serialize RNG state, per-env shuffled task orders, cursors, and epochs."""
        orders: dict[str, list[int] | None] = {}
        for env_name, rows in self.examples.items():
            orders[env_name] = None if rows is None else [row["task_idx"] for row in rows]
        return {
            "version": TRAIN_SOURCE_STATE_VERSION,
            "seed": self.seed,
            "rng_state": self.rng.getstate(),
            "cursors": dict(self.cursors),
            "epochs": dict(self.epochs),
            "num_tasks": dict(self.num_tasks),
            "orders": orders,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore RNG state, shuffled task orders, cursors, and epochs.

        Environments added since the checkpoint keep their fresh initialization;
        finite environments whose ``num_tasks`` changed are re-initialized with a
        warning rather than crashing on out-of-range task indices.
        """
        if not state:
            return
        saved_rng = state.get("rng_state")
        if saved_rng is not None:
            self.rng.setstate(saved_rng)

        saved_cursors: dict[str, int] = state.get("cursors", {})
        saved_epochs: dict[str, int] = state.get("epochs", {})
        saved_orders: dict[str, list[int] | None] = state.get("orders", {})
        saved_num_tasks: dict[str, int | None] = state.get("num_tasks", {})

        for env_name in self.env_names:
            if env_name not in saved_cursors:
                get_logger().info(f"TrainSource: env '{env_name}' not found in checkpoint; keeping fresh shuffle.")
                continue

            cur_num_tasks = self.num_tasks[env_name]
            prev_num_tasks = saved_num_tasks.get(env_name, cur_num_tasks)
            if cur_num_tasks != prev_num_tasks:
                get_logger().warning(
                    f"TrainSource: env '{env_name}' num_tasks changed ({prev_num_tasks} -> {cur_num_tasks}); "
                    "re-initializing cursor for this env."
                )
                continue

            if cur_num_tasks is None:
                self.examples[env_name] = None
                self.cursors[env_name] = int(saved_cursors[env_name])
                self.epochs[env_name] = int(saved_epochs.get(env_name, 0))
            else:
                saved_order = saved_orders.get(env_name)
                if not isinstance(saved_order, list) or any(
                    not isinstance(i, int) or i < 0 or i >= cur_num_tasks for i in saved_order
                ):
                    get_logger().warning(
                        f"TrainSource: invalid saved task order for env '{env_name}'; keeping fresh shuffle."
                    )
                    continue
                self.examples[env_name] = [{"task_idx": i, "env_name": env_name} for i in saved_order]
                cursor = int(saved_cursors[env_name])
                self.cursors[env_name] = max(0, min(cursor, len(saved_order)))
                self.epochs[env_name] = int(saved_epochs.get(env_name, 0))

    def next_example(
        self,
        available_permits: int,
        *,
        eligible_envs: set[str] | None = None,
    ) -> dict | None:
        if eligible_envs is None:
            env_name = self.rng.choices(self.env_names, weights=self.weights, k=1)[0]
            if self.env_costs[env_name] > available_permits:
                return None
        else:
            candidates = [
                (name, weight)
                for name, weight in zip(self.env_names, self.weights)
                if name in eligible_envs and self.env_costs[name] <= available_permits
            ]
            if not candidates:
                return None
            cand_names, cand_weights = zip(*candidates)
            env_name = self.rng.choices(cand_names, weights=cand_weights, k=1)[0]
        rows = self.examples[env_name]
        cursor = self.cursors[env_name]
        if rows is None:  # infinite env: the cursor is the task_idx
            self.cursors[env_name] = cursor + 1
            return {"task_idx": cursor, "env_name": env_name}
        if cursor >= len(rows):
            self.epochs[env_name] += 1
            num_tasks = self.num_tasks[env_name]
            assert num_tasks is not None
            if len(rows) < num_tasks:
                # Epoch 0 ran with excluded tasks; once unseen tasks are exhausted,
                # subsequent epochs shuffle over the full task pool.
                rows = [{"task_idx": i, "env_name": env_name} for i in range(num_tasks)]
                self.examples[env_name] = rows
            self.rng.shuffle(rows)
            cursor = 0
        example = rows[cursor]
        self.cursors[env_name] = cursor + 1
        return example
