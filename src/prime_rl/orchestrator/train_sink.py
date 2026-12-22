"""TrainSink: three-level rollout sink for the training side.

1. ``process_rollout`` — eager per-rollout tokenization (overlaps with
   dispatcher producing more rollouts), then the env algorithm's
   ``finalize_rollout`` (rollout-local scoring + any reference I/O). Errored
   rollouts skip this.
2. ``process_group`` — filters errored rollouts, hands survivors to the env
   algorithm's ``finalize_group`` (advantages + per-sample wire stamping),
   runs the pre-batch filter pass.
3. ``process_batch`` — applies post-batch filter annotations and assembles
   the trainer-bound ``TrainingSample`` list. Returns a ``TrainBatch``.

``add()`` returns ``TrainBatch | None``. I/O concerns (ship to trainer,
save_rollouts, monitor.log) live on the orchestrator.
"""

from __future__ import annotations

import asyncio
import math
import uuid
from collections import defaultdict

from prime_rl.configs.orchestrator import OrchestratorConfig, SampleMixerConfig
from prime_rl.orchestrator.envs import TrainEnvs
from prime_rl.orchestrator.filters import RolloutFilter, apply_filters
from prime_rl.orchestrator.metrics import TrainRollouts
from prime_rl.orchestrator.trajectories import trace_to_samples
from prime_rl.orchestrator.types import Rollout, TrainBatch
from prime_rl.transport import TrainingSample
from prime_rl.utils.logger import get_logger


def payload_tokens(rollout: Rollout) -> int:
    """Token cost of the rollout's trainer-bound payload — the samples built by
    ``process_rollout``. This is what actually ships: forked traces can drop
    branches with no trainable tokens, so ``Trace.num_total_tokens`` (which sums
    over all branches) may overcount. For linear traces the two agree.

    Zero-payload rollouts (no trainable samples at all) fall back to the trace
    total so they still advance token batching — a degenerate all-zero-payload
    stream then ships empty batches and trips the orchestrator's
    consecutive-empty-batch abort instead of stalling the readiness check."""
    return sum(len(sample.token_ids) for sample in rollout.samples) or rollout.num_total_tokens


def allocate_env_quotas(total: int, ratios: dict[str, float]) -> dict[str, int]:
    """Allocate ``total`` units proportionally across environments using the
    largest-remainder (Hamilton) method so quotas sum exactly to ``total``."""
    ratio_sum = sum(ratios.values())
    if ratio_sum <= 0 or not ratios:
        return {name: 0 for name in ratios}
    raw = {name: total * (r / ratio_sum) for name, r in ratios.items()}
    floors = {name: math.floor(v) for name, v in raw.items()}
    remainder = total - sum(floors.values())
    order = sorted(ratios.keys(), key=lambda n: (-(raw[n] - floors[n]), n))
    for name in order[:remainder]:
        floors[name] += 1
    return floors


def compute_env_max_quotas(base_quotas: dict[str, int], total: int, batch_slack: float) -> dict[str, int]:
    """Compute per-env upper bounds for a single batch from proportional base
    quotas and relative ``batch_slack`` (``0.0`` enforces strict exact quotas)."""
    if batch_slack == 0.0:
        return dict(base_quotas)
    return {name: min(total, max(q, math.ceil(q * (1.0 + batch_slack)))) for name, q in base_quotas.items()}


class TrainSink:
    """Three-level train sink. Constructed once, fed via ``add(rollout)``."""

    def __init__(
        self,
        config: OrchestratorConfig,
        *,
        tokenizer,
        train_envs: TrainEnvs,
        mm_token_type_ids_mapping: dict[int, int] | None,
        batch_size: int | None,
        token_batch_size: int | None,
        pre_filters: list[RolloutFilter],
        post_filters: list[RolloutFilter],
    ) -> None:
        assert (batch_size is None) != (token_batch_size is None), (
            "Exactly one of batch_size / token_batch_size must be set"
        )
        self.config = config
        self.tokenizer = tokenizer
        self.train_envs = train_envs
        self.mm_token_type_ids_mapping = mm_token_type_ids_mapping
        self.batch_size = batch_size
        self.token_batch_size = token_batch_size
        self.pre_filters = pre_filters
        self.post_filters = post_filters

        # Observation window for the next shipped batch: rollouts of groups
        # finalized since the last ship (errored + filtered + survivors).
        # In-progress groups stay out until they finalize.
        self.pending_rollouts: TrainRollouts = TrainRollouts()
        # Keyed by the dispatcher's group UUID. ``(env_name, task_idx)``
        # isn't unique — the same task can be re-sampled while an
        # earlier group is still in flight
        self.pending_groups: dict[uuid.UUID, list[Rollout]] = defaultdict(list)
        self.pending_batch: list[Rollout] = []
        # Running payload-token total of ``pending_batch`` (token-batched
        # runs), kept in sync on append/pop so the readiness check never
        # re-sums per arrival.
        self.pending_tokens: int = 0

        # Reset by the orchestrator after each ship via ``reset_pre_filter_stats``
        self.pre_filter_seen = 0
        self.pre_filter_dropped = 0
        self.pre_filter_dropped_by_name: dict[str, int] = {}

        # Optional per-env Sample Mixer quotas (enabled only when configured
        # and there are multiple train environments).
        sample_mixer: SampleMixerConfig | None = getattr(config, "sample_mixer", None)
        envs = list(train_envs)
        self.mixer_enabled: bool = sample_mixer is not None and sample_mixer.enabled and len(envs) > 1
        self.env_base_quotas: dict[str, int] = {}
        self.env_max_quotas: dict[str, int] = {}
        if self.mixer_enabled:
            assert sample_mixer is not None
            ratios = {e.name: float(e.config.ratio) for e in envs}
            target_total = batch_size if batch_size is not None else (token_batch_size or 0)
            self.env_base_quotas = allocate_env_quotas(target_total, ratios)
            self.env_max_quotas = compute_env_max_quotas(self.env_base_quotas, target_total, sample_mixer.batch_slack)

    def group_size_for(self, env_name: str) -> int:
        return self.train_envs.get(env_name).config.group_size

    def in_progress_groups(self) -> list[list[Rollout]]:
        """Per-rollout groups currently accumulating in ``pending_groups`` —
        i.e. groups that haven't hit ``group_size`` yet, so the pipeline log
        can reflect partial-group progress. Skips group-scoring envs (whose
        rollouts only make sense as a unit — the user expects per-group
        fill, not per-rollout, for those)."""
        out: list[list[Rollout]] = []
        for rollouts in self.pending_groups.values():
            if not rollouts:
                continue
            env_name = rollouts[0].env_name
            if self.train_envs.get(env_name).requires_group_scoring:
                continue
            out.append(rollouts)
        return out

    def usable_progress(self) -> int:
        """Progress toward shipping the next batch, respecting per-env upper
        quotas when the sample mixer is active."""
        if not self.mixer_enabled:
            return len(self.pending_batch) if self.batch_size is not None else self.pending_tokens
        if self.batch_size is not None:
            counts = self.pending_batch_by_env()
            return sum(min(counts.get(env_name, 0), max_q) for env_name, max_q in self.env_max_quotas.items())
        tokens_by_env: dict[str, int] = defaultdict(int)
        for r in self.pending_batch:
            tokens_by_env[r.env_name] += payload_tokens(r)
        return sum(min(tokens_by_env.get(env_name, 0), max_q) for env_name, max_q in self.env_max_quotas.items())

    def batch_progress(self) -> tuple[int, int, str]:
        """``(current, target, unit)`` for the train batch — counts only
        ``pending_batch`` (survivors of finalized groups, queued for the
        trainer), so it's an honest 0→target fill. Partial-group arrivals are
        reported separately by ``buffered_count()``."""
        if self.batch_size is not None:
            current = min(self.usable_progress(), self.batch_size) if self.mixer_enabled else len(self.pending_batch)
            return current, self.batch_size, "rollouts"
        assert self.token_batch_size is not None
        current = min(self.usable_progress(), self.token_batch_size) if self.mixer_enabled else self.pending_tokens
        return current, self.token_batch_size, "tokens"

    def buffered_count(self) -> int:
        """Rollouts that have arrived but sit in not-yet-complete groups
        (non-group-scoring envs) — buffered in the sink ahead of the batch."""
        return sum(len(group) for group in self.in_progress_groups())

    def pending_batch_by_env(self) -> dict[str, int]:
        """Per-env breakdown of ``batch_progress()`` (``pending_batch`` only);
        values sum to the aggregate."""
        counts: dict[str, int] = defaultdict(int)
        for r in self.pending_batch:
            counts[r.env_name] += 1
        return dict(counts)

    def buffered_and_pending_by_env(self) -> dict[str, int]:
        """Per-env total of rollouts sitting in ``pending_batch`` plus
        incomplete ``pending_groups`` (used by the dispatcher's sample-mixer
        inflight cap so fast envs don't over-produce while waiting)."""
        counts: dict[str, int] = defaultdict(int)
        for r in self.pending_batch:
            counts[r.env_name] += 1
        for group in self.pending_groups.values():
            for r in group:
                counts[r.env_name] += 1
        return dict(counts)

    async def add(self, rollout: Rollout) -> TrainBatch | None:
        """Process one arrival; finalize the group on the ``group_size``-th
        arrival; return a ``TrainBatch`` if the finalization pushed (or left)
        the batch over its threshold. Arrivals into still-incomplete groups
        never ship a batch."""
        await self.process_rollout(rollout)
        env_name = rollout.env_name
        self.pending_groups[rollout.group_id].append(rollout)
        if len(self.pending_groups[rollout.group_id]) < self.group_size_for(env_name):
            return None
        await self.process_group(rollout.group_id)
        # ``pending_batch`` only grows on group finalization, so readiness is
        # only re-checked here — the window of a shipped batch then always
        # contains at least the group that finalized it.
        ready = (
            self.usable_progress() >= self.batch_size
            if self.batch_size is not None
            else self.usable_progress() >= (self.token_batch_size or 0)
        )
        if ready:
            return self.process_batch()
        return None

    async def process_rollout(self, rollout: Rollout) -> None:
        """Build training samples from the rollout's Trace (one per branch), walking the
        message graph. Training is renderer-only across all modes (RL/OPD student, SFT teacher),
        so every node already carries its tokens. Errored rollouts are dropped at the group
        level, so skip them here."""
        if rollout.has_error:
            return
        samples = await asyncio.to_thread(
            trace_to_samples,
            rollout,
            env_name=rollout.env_name,
            mm_token_type_ids_mapping=self.mm_token_type_ids_mapping,
        )
        rollout.samples = samples or []
        # Arrival phase: rollout-local scoring (raw reward, echo observation
        # weighting, opd/opsd reference logprobs) runs as soon as the rollout is
        # tokenized — before its group is complete.
        await self.train_envs.get(rollout.env_name).algorithm.finalize_rollout(rollout)

    async def process_group(self, group_id: uuid.UUID) -> None:
        """Finalize one GRPO group: drop errored rollouts (the whole group
        when ``requires_group_scoring`` and any failed), assign advantages,
        run pre-batch filters, append survivors to ``pending_batch``."""
        group = self.pending_groups.pop(group_id, [])
        if not group:
            return
        # Window membership follows group finalization, not arrival: a rollout
        # only becomes observable (metrics / persistence) once its whole group
        # is finalized, so a batch's window never claims rollouts of a group
        # that ships later. Dropped groups still land here — they were observed.
        for r in group:
            self.pending_rollouts.append(r)
        env_name = group[0].env_name
        task_idx = group[0].task.data.idx
        survivors = [r for r in group if not r.has_error]
        num_errored = len(group) - len(survivors)

        # Group-scoring envs: any failure makes survivors' rewards unsafe
        # (computed relative to the missing ones)
        env = self.train_envs.get(env_name)
        if num_errored > 0 and env.requires_group_scoring:
            get_logger().debug(
                f"Finished group | env={env_name} task_idx={task_idx} | "
                f"rollouts={len(group)} (errored={num_errored}) | dropped: group-scored partial"
            )
            return
        if not survivors:
            get_logger().debug(
                f"Finished group | env={env_name} task_idx={task_idx} | "
                f"rollouts={len(group)} (errored={num_errored}) | dropped: all failed"
            )
            return

        # Advantages + per-sample wire stamping (advantage stream, loss
        # routing) are the algorithm's job (finalize_group); the sink only
        # owns the grouping mechanics.
        await env.algorithm.finalize_group(survivors)

        # The env has a single sampling temperature; fan it out per token
        # (context tokens are masked out, so their temperature is don't-care).
        temperature = env.sampling_args["temperature"]
        for r in survivors:
            for sample in r.samples:
                sample.temperatures = [temperature] * len(sample.token_ids)

        if self.pre_filters:
            apply_filters(self.pre_filters, survivors)
        filtered_by_name: dict[str, int] = {}
        num_filtered = 0
        for r in survivors:
            self.pre_filter_seen += 1
            if r.is_filtered:
                self.pre_filter_dropped += 1
                num_filtered += 1
                for filt in self.pre_filters:
                    if filt.enforce and r.filter_results.get(filt.name):
                        name = filt.name
                        self.pre_filter_dropped_by_name[name] = self.pre_filter_dropped_by_name.get(name, 0) + 1
                        filtered_by_name[name] = filtered_by_name.get(name, 0) + 1
                continue
            # Reset annotations so the post-batch filter pass starts clean
            r.filter_results = {}
            r.is_filtered = False
            self.pending_batch.append(r)
            if self.token_batch_size is not None:
                self.pending_tokens += payload_tokens(r)

        # Per-group summary. One line per finalized group; per-filter
        # detection breakdown lives at debug level in ``apply_filters``
        rewards = [r.reward for r in survivors]
        avg_reward = sum(rewards) / len(rewards) if rewards else 0.0
        filter_str = ", ".join(f"{n}={c}" for n, c in filtered_by_name.items()) if filtered_by_name else "—"
        get_logger().debug(
            f"Finished group | env={env_name} task_idx={task_idx} | "
            f"rollouts={len(group)} (errored={num_errored}, filtered={num_filtered}) | "
            f"reward={avg_reward:.4f} | filters: {filter_str}"
        )

    def _pop_mixed_rollout_cohort(self) -> list[Rollout]:
        """Select ``batch_size`` rollouts respecting per-env base/max quotas
        while preserving FIFO order within each environment."""
        assert self.batch_size is not None
        selected: set[int] = set()
        taken: dict[str, int] = defaultdict(int)

        # Pass 1: grant each env up to its proportional base quota in FIFO order
        for i, r in enumerate(self.pending_batch):
            base_q = self.env_base_quotas.get(r.env_name, 0)
            if taken[r.env_name] < base_q:
                selected.add(i)
                taken[r.env_name] += 1

        # Pass 2: fill any remaining slots in global FIFO order up to max_quota
        if len(selected) < self.batch_size:
            for i, r in enumerate(self.pending_batch):
                if i in selected:
                    continue
                max_q = self.env_max_quotas.get(r.env_name, self.batch_size)
                if taken[r.env_name] < max_q:
                    selected.add(i)
                    taken[r.env_name] += 1
                    if len(selected) >= self.batch_size:
                        break

        cohort = [r for i, r in enumerate(self.pending_batch) if i in selected]
        self.pending_batch = [r for i, r in enumerate(self.pending_batch) if i not in selected]
        return cohort

    def _pop_mixed_token_cohort(self) -> list[Rollout]:
        """Select rollouts summing to at least ``token_batch_size`` tokens
        while respecting per-env base/max token quotas in FIFO order."""
        assert self.token_batch_size is not None
        selected: set[int] = set()
        taken_tokens: dict[str, int] = defaultdict(int)
        total_selected_tokens = 0

        # Pass 1: grant each env up to its proportional base token quota
        for i, r in enumerate(self.pending_batch):
            base_q = self.env_base_quotas.get(r.env_name, 0)
            if taken_tokens[r.env_name] < base_q:
                tok = payload_tokens(r)
                selected.add(i)
                taken_tokens[r.env_name] += tok
                total_selected_tokens += tok

        # Pass 2: fill remaining token budget in global FIFO order up to max_quota
        if total_selected_tokens < self.token_batch_size:
            for i, r in enumerate(self.pending_batch):
                if i in selected:
                    continue
                max_q = self.env_max_quotas.get(r.env_name, self.token_batch_size)
                if taken_tokens[r.env_name] < max_q:
                    tok = payload_tokens(r)
                    selected.add(i)
                    taken_tokens[r.env_name] += tok
                    total_selected_tokens += tok
                    if total_selected_tokens >= self.token_batch_size:
                        break

        cohort = [r for i, r in enumerate(self.pending_batch) if i in selected]
        self.pending_batch = [r for i, r in enumerate(self.pending_batch) if i not in selected]
        self.pending_tokens -= total_selected_tokens
        return cohort

    def process_batch(self) -> TrainBatch:
        """Pop a cohort off ``pending_batch`` (by rollout count when
        ``batch_size`` is set, by token count when ``token_batch_size`` is
        set), apply post-batch filter annotations, and assemble the
        trainer-bound ``TrainingSample`` list. Overflow stays for the next
        batch."""
        if self.mixer_enabled:
            cohort = self._pop_mixed_rollout_cohort() if self.batch_size is not None else self._pop_mixed_token_cohort()
        elif self.batch_size is not None:
            cohort = self.pending_batch[: self.batch_size]
            self.pending_batch = self.pending_batch[self.batch_size :]
        else:
            assert self.token_batch_size is not None
            cut = 0
            running = 0
            for i, r in enumerate(self.pending_batch):
                running += payload_tokens(r)
                cut = i + 1
                if running >= self.token_batch_size:
                    break
            cohort = self.pending_batch[:cut]
            self.pending_batch = self.pending_batch[cut:]
            self.pending_tokens -= running

        if self.post_filters:
            apply_filters(self.post_filters, cohort)

        # Samples are pre-built by ``process_rollout``; ``process_group`` already stamped the
        # advantage stream and loss routing on each sample. Filtered rollouts don't ship.
        samples: list[TrainingSample] = [sample for r in cohort if not r.is_filtered for sample in r.samples]

        # ``rollouts`` is the observation window — every rollout of every group finalized since the
        # last ship (errored + filtered + survivors) — while ``samples`` is the shipped cohort's
        # trainable payload. ``rollouts.effective`` / ``rollouts.metrics`` derive the clean subset +
        # metric views on demand. Reset the window only when the batch actually ships (non-empty
        # samples) — an empty batch is dropped unlogged by the orchestrator, so keep accumulating its
        # finalized groups (and any overflow) into the next shipped batch's window.
        rollouts = self.pending_rollouts
        if samples:
            self.pending_rollouts = TrainRollouts()
        return TrainBatch(rollouts=rollouts, samples=samples)

    def reset_pre_filter_stats(self) -> None:
        self.pre_filter_seen = 0
        self.pre_filter_dropped = 0
        self.pre_filter_dropped_by_name.clear()
