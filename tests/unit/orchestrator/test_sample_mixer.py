import asyncio
import uuid
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from prime_rl.configs.orchestrator import OrchestratorConfig, SampleMixerConfig
from prime_rl.orchestrator.dispatcher import RolloutDispatcher
from prime_rl.orchestrator.filters import GibberishFilter, RepetitionFilter, ZeroAdvantageFilter
from prime_rl.orchestrator.train_sink import TrainSink, allocate_env_quotas, compute_env_max_quotas
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.orchestrator.types import GroupState, InflightRollout, Policy


class _FakeTrainEnvs:
    def __init__(self, envs):
        self._envs = list(envs)
        self._by_name = {e.name: e for e in self._envs}

    def __iter__(self):
        return iter(self._envs)

    def __len__(self):
        return len(self._envs)

    def get(self, name: str):
        return self._by_name[name]


def _make_env(name: str, *, ratio: float = 1.0, group_size: int = 4, num_tasks: int = 100, group_scoring: bool = False):
    algo = SimpleNamespace(
        finalize_rollout=AsyncMock(),
        finalize_group=AsyncMock(),
    )
    sampler = SimpleNamespace(samples_from_live_policy=True, pool=SimpleNamespace(model_name="m"))
    return SimpleNamespace(
        name=name,
        num_tasks=num_tasks,
        requires_group_scoring=group_scoring,
        sampling_args={"temperature": 1.0},
        algorithm=algo,
        sampler=sampler,
        config=SimpleNamespace(ratio=ratio, group_size=group_size),
    )


def _make_rollout(env_name: str, task_idx: int, *, n_tokens: int = 10, group_id: uuid.UUID | None = None):
    sample = SimpleNamespace(token_ids=list(range(n_tokens)), temperatures=None, env_name=env_name)
    return SimpleNamespace(
        env_name=env_name,
        group_id=group_id or uuid.uuid4(),
        has_error=False,
        num_turns=1,
        is_filtered=False,
        filter_results={},
        reward=1.0,
        samples=[sample],
        num_total_tokens=n_tokens,
        task=SimpleNamespace(data=SimpleNamespace(idx=task_idx)),
    )


def _make_sink(
    envs,
    *,
    batch_size: int | None = 16,
    token_batch_size: int | None = None,
    sample_mixer: SampleMixerConfig | None = None,
) -> TrainSink:
    cfg = SimpleNamespace(sample_mixer=sample_mixer)
    return TrainSink(
        cfg,  # type: ignore[arg-type]
        tokenizer=None,
        train_envs=_FakeTrainEnvs(envs),  # type: ignore[arg-type]
        mm_token_type_ids_mapping=None,
        batch_size=batch_size,
        token_batch_size=token_batch_size,
        pre_filters=[],
        post_filters=[],
    )


@pytest.mark.parametrize("stage", ["pre", "post", "both", "handoff"])
def test_train_sink_monitor_hits_do_not_bypass_enforcement(stage):
    sink = _make_sink([_make_env("test")], batch_size=4)
    filters = [
        GibberishFilter("gibberish", token_id_threshold=100_000, logprob_threshold=-15.0),
        RepetitionFilter("repetition", window=2, logprob_threshold=-0.01),
        ZeroAdvantageFilter("zero_advantage"),
    ]
    if stage in {"pre", "both"}:
        sink.pre_filters = filters
    elif stage == "handoff":
        sink.pre_filters = filters[:-1]
    if stage in {"post", "both", "handoff"}:
        sink.post_filters = filters
    group_id = uuid.uuid4()
    group = [_make_rollout("test", 0, n_tokens=3, group_id=group_id) for _ in range(4)]
    for i, rollout in enumerate(group):
        rollout.branches = [
            SimpleNamespace(token_ids=[120_000, 1, 2], logprobs=[-20.0, -0.001, -0.001], sampled_mask=[True] * 3)
        ]
        rollout.advantages = [float(i % 2)] * 3
    sink.pending_groups[group_id] = group

    asyncio.run(sink.process_group(group_id))
    if stage == "handoff":
        assert len(sink.pending_batch) == 4
        assert all(r.filter_results == {} for r in group)
    batch = sink.process_batch()

    assert len(batch.samples) == 2
    assert batch.samples[0] is group[1].samples[0]
    assert batch.samples[1] is group[3].samples[0]
    assert group[0].is_filtered and group[2].is_filtered
    assert not group[1].is_filtered and not group[3].is_filtered
    assert group[0].filter_results == {"gibberish": True, "repetition": True, "zero_advantage": True}
    assert sink.pre_filter_seen == 4
    assert sink.pre_filter_dropped == (2 if stage in {"pre", "both"} else 0)
    assert sink.pre_filter_dropped_by_name == ({"zero_advantage": 2} if stage in {"pre", "both"} else {})


def test_allocate_env_quotas_exact_sum_and_proportions():
    quotas = allocate_env_quotas(1024, {"math": 0.25, "ifeval": 0.35, "eu": 0.25, "safety": 0.15})
    assert sum(quotas.values()) == 1024
    assert quotas == {"math": 256, "ifeval": 358, "eu": 256, "safety": 154}

    # Equal non-divisible split uses deterministic tie-break
    eq = allocate_env_quotas(10, {"a": 1.0, "b": 1.0, "c": 1.0})
    assert sum(eq.values()) == 10
    assert eq == {"a": 4, "b": 3, "c": 3}


def test_compute_env_max_quotas_strict_and_slack():
    base = {"fast": 154, "slow": 870}
    strict = compute_env_max_quotas(base, 1024, 0.0)
    assert strict == base

    soft = compute_env_max_quotas(base, 1024, 0.25)
    assert soft["fast"] == 193  # ceil(154 * 1.25)
    assert soft["slow"] == 1024  # capped at batch_size


def test_train_source_eligible_envs_filtering():
    envs = [
        _make_env("fast", ratio=0.8, group_size=4),
        _make_env("slow", ratio=0.2, group_size=4),
        _make_env("group_only", ratio=0.5, group_size=8, group_scoring=True),
    ]
    src = TrainSource(envs, seed=42)

    # When 'fast' is excluded via eligible_envs, every draw comes from 'slow'
    draws = [src.next_example(4, eligible_envs={"slow", "group_only"}) for _ in range(20)]
    assert all(d is not None and d["env_name"] == "slow" for d in draws)

    # When no eligible env fits available_permits, returns None
    assert src.next_example(4, eligible_envs={"group_only"}) is None
    assert src.next_example(16, eligible_envs=set()) is None


def test_train_sink_strict_sample_mixer_blocks_fast_env_flood():
    """With batch_slack=0.0, a fast env flooding pending_batch cannot ship a batch
    until slow envs meet their exact quotas; overflow carries into the next batch."""
    envs = [
        _make_env("fast", ratio=0.25, group_size=4),
        _make_env("slow", ratio=0.75, group_size=4),
    ]
    sink = _make_sink(envs, batch_size=16, sample_mixer=SampleMixerConfig(batch_slack=0.0))
    assert sink.env_base_quotas == {"fast": 4, "slow": 12}
    assert sink.env_max_quotas == {"fast": 4, "slow": 12}

    # Fast env floods 32 rollouts (2x full batch_size!)
    for i in range(32):
        sink.pending_batch.append(_make_rollout("fast", i))
    # Usable progress is capped at fast's max_quota (4), not 32
    assert sink.usable_progress() == 4
    assert sink.batch_progress() == (4, 16, "rollouts")

    # Slow env delivers 12 rollouts -> batch becomes ready with exact 4 fast + 12 slow
    for i in range(12):
        sink.pending_batch.append(_make_rollout("slow", 100 + i))
    assert sink.usable_progress() == 16

    batch = sink.process_batch()
    counts = Counter(s.env_name for s in batch.samples)
    assert counts == {"fast": 4, "slow": 12}

    # FIFO order preserved: fast shipped task_idx 0..3, leaving 4..31 in pending_batch
    fast_remaining = [r.task.data.idx for r in sink.pending_batch if r.env_name == "fast"]
    assert fast_remaining == list(range(4, 32))


def test_train_sink_soft_sample_mixer_caps_surplus_and_allows_slack():
    """With batch_slack=0.25, fast env is capped at +25% over its target ratio
    rather than flooding the batch, while healthy envs can absorb a straggler."""
    envs = [
        _make_env("fast", ratio=0.2, group_size=4),
        _make_env("mid", ratio=0.4, group_size=4),
        _make_env("slow", ratio=0.4, group_size=4),
    ]
    sink = _make_sink(envs, batch_size=20, sample_mixer=SampleMixerConfig(batch_slack=0.25))
    # Base quotas: fast=4, mid=8, slow=8; max quotas: fast=5, mid=10, slow=10
    assert sink.env_base_quotas == {"fast": 4, "mid": 8, "slow": 8}
    assert sink.env_max_quotas == {"fast": 5, "mid": 10, "slow": 10}

    # Fast dumps 20 rollouts, mid dumps 12, slow only has 5 -> usable = 5 + 10 + 5 = 20!
    for i in range(20):
        sink.pending_batch.append(_make_rollout("fast", i))
    for i in range(12):
        sink.pending_batch.append(_make_rollout("mid", i))
    for i in range(4):
        sink.pending_batch.append(_make_rollout("slow", i))
    # Only 5 + 10 + 4 = 19 usable -> NOT ready yet!
    assert sink.usable_progress() == 19

    sink.pending_batch.append(_make_rollout("slow", 4))
    assert sink.usable_progress() == 20
    batch = sink.process_batch()
    counts = Counter(s.env_name for s in batch.samples)
    assert sum(counts.values()) == 20
    assert counts["fast"] <= 5  # strictly bounded by max_quota
    assert counts["mid"] <= 10
    assert counts["slow"] == 5


def test_train_sink_token_batch_mode_with_sample_mixer():
    envs = [
        _make_env("fast", ratio=0.25, group_size=2),
        _make_env("slow", ratio=0.75, group_size=2),
    ]
    sink = _make_sink(
        envs,
        batch_size=None,
        token_batch_size=100,
        sample_mixer=SampleMixerConfig(batch_slack=0.0),
    )
    assert sink.env_base_quotas == {"fast": 25, "slow": 75}

    # Fast dumps 200 tokens -> usable capped at 25
    for i in range(8):
        sink.pending_batch.append(_make_rollout("fast", i, n_tokens=25))
        sink.pending_tokens += 25
    assert sink.usable_progress() == 25

    for i in range(3):
        sink.pending_batch.append(_make_rollout("slow", i, n_tokens=25))
        sink.pending_tokens += 25
    assert sink.usable_progress() == 100

    batch = sink.process_batch()
    tok_counts = Counter()
    for s in batch.samples:
        tok_counts[s.env_name] += len(s.token_ids)
    assert tok_counts == {"fast": 25, "slow": 75}
    assert sink.pending_tokens == 175


def test_train_sink_disabled_and_single_env_preserve_fifo():
    envs = [_make_env("fast", ratio=0.2), _make_env("slow", ratio=0.8)]
    sink = _make_sink(envs, batch_size=8, sample_mixer=None)
    assert not sink.mixer_enabled
    for i in range(8):
        sink.pending_batch.append(_make_rollout("fast", i))
    batch = sink.process_batch()
    assert len(batch.samples) == 8
    assert all(s.env_name == "fast" for s in batch.samples)

    # Single env ignores sample_mixer cleanly
    single = _make_sink([_make_env("only", ratio=1.0)], batch_size=4, sample_mixer=SampleMixerConfig())
    assert not single.mixer_enabled


def test_dispatcher_per_env_inflight_caps_and_no_deadlock_floor():
    envs = _FakeTrainEnvs(
        [
            _make_env("fast", ratio=0.2, group_size=8),
            _make_env("slow", ratio=0.8, group_size=8),
        ]
    )
    src = TrainSource(envs, seed=42)
    pending = {"fast": 0, "slow": 0}
    disp = RolloutDispatcher(
        train_envs=envs,  # type: ignore[arg-type]
        eval_envs=None,
        train_source=src,
        eval_source=None,
        policy_pool=SimpleNamespace(),  # type: ignore[arg-type]
        policy=Policy(),
        max_inflight_rollouts=100,
        tasks_per_minute=None,
        max_off_policy_steps=2,
        sample_mixer=SampleMixerConfig(inflight_headroom=1.5),
        batch_size=100,
        pending_by_env_fn=lambda: dict(pending),
    )
    assert disp.env_inflight_caps == {"fast": 30, "slow": 120}

    # When fast accumulates 30 in sink pending, fast becomes ineligible while slow stays eligible
    pending["fast"] = 30
    assert disp._eligible_train_envs() == {"slow"}
    for _ in range(10):
        g = disp.next_fresh_group("train", envs)
        assert g is not None and g.env_name == "slow"

    # Open unscheduled group rollouts also count toward occupancy
    pending["fast"] = 24
    disp.groups[uuid.uuid4()] = GroupState(
        kind="train", env_name="fast", task_idx=0, rollouts_to_schedule=6, target_rollouts=8
    )
    assert disp._eligible_train_envs() == {"slow"}

    # Inflight rollouts also count toward occupancy
    disp.groups.clear()
    pending["fast"] = 22
    dummy_task = asyncio.new_event_loop().create_future()
    disp.inflight[dummy_task] = InflightRollout(  # type: ignore[index]
        kind="train", env_name="fast", group_id=uuid.uuid4(), policy_version=0, rollout_count=8
    )
    assert disp._eligible_train_envs() == {"slow"}

    # Even when oversampling_factor < 1.0 (max_inflight < batch_size), cap floors at batch_size
    disp_small = RolloutDispatcher(
        train_envs=envs,  # type: ignore[arg-type]
        eval_envs=None,
        train_source=src,
        eval_source=None,
        policy_pool=SimpleNamespace(),  # type: ignore[arg-type]
        policy=Policy(),
        max_inflight_rollouts=40,
        tasks_per_minute=None,
        max_off_policy_steps=2,
        sample_mixer=SampleMixerConfig(inflight_headroom=1.0),
        batch_size=100,
    )
    assert disp_small.env_inflight_caps == {"fast": 20, "slow": 80}


def test_sample_mixer_config_validation():
    cfg = OrchestratorConfig(
        batch_size=64,
        sample_mixer=SampleMixerConfig(enabled=True, inflight_headroom=1.5, batch_slack=0.25),
    )
    assert cfg.sample_mixer is not None
    assert cfg.sample_mixer.inflight_headroom == 1.5
    assert cfg.sample_mixer.batch_slack == 0.25

    with pytest.raises(Exception):
        SampleMixerConfig(inflight_headroom=0.5)
    with pytest.raises(Exception):
        SampleMixerConfig(batch_slack=-0.1)


def test_end_to_end_heterogeneous_fast_vs_slow_dispatch_and_sink():
    """Simulate a 20x speed gap (fast /no_think vs slow /think) across 3 batches:
    with sample_mixer enabled, every batch ships without deadlock and keeps the
    fast environment strictly within its configured max_quota."""

    async def run() -> None:
        async def _run_rollout(env_name: str, delay: float, task_idx: int):
            await asyncio.sleep(delay)
            return _make_rollout(env_name, task_idx)

        def _make_async_env(name: str, ratio: float, delay: float):
            env = _make_env(name, ratio=ratio, group_size=4, num_tasks=200)
            env.sampler = SimpleNamespace(
                samples_from_live_policy=True,
                pool=SimpleNamespace(
                    model_name="m",
                    select_train_client=AsyncMock(
                        return_value=SimpleNamespace(base_url="http://localhost:8000", headers={})
                    ),
                ),
            )
            env.run_rollout = lambda *, client, task_idx, model_name, cache_salt: _run_rollout(name, delay, task_idx)
            return env

        envs = _FakeTrainEnvs(
            [
                _make_async_env("fast_nothink", ratio=0.25, delay=0.002),
                _make_async_env("slow_think", ratio=0.75, delay=0.04),
            ]
        )
        mixer = SampleMixerConfig(enabled=True, inflight_headroom=1.5, batch_slack=0.25)
        sink = _make_sink(envs, batch_size=16, sample_mixer=mixer)
        src = TrainSource(envs, seed=42)
        disp = RolloutDispatcher(
            train_envs=envs,  # type: ignore[arg-type]
            eval_envs=None,
            train_source=src,
            eval_source=None,
            policy_pool=SimpleNamespace(),  # type: ignore[arg-type]
            policy=Policy(version=0, model_name="m"),
            max_inflight_rollouts=24,
            tasks_per_minute=None,
            max_off_policy_steps=4,
            sample_mixer=mixer,
            batch_size=16,
            pending_by_env_fn=sink.buffered_and_pending_by_env,
        )

        # Avoid calling trace_to_samples (already pre-populated in _make_rollout)
        sink.process_rollout = AsyncMock()  # type: ignore[method-assign]

        disp_task = asyncio.create_task(disp.start())
        shipped: list[Counter] = []
        try:
            while len(shipped) < 3:
                rollout = await asyncio.wait_for(disp.out_q.get(), timeout=5.0)
                batch = await sink.add(rollout)
                if batch is not None:
                    shipped.append(Counter(s.env_name for s in batch.samples))
        finally:
            await disp.stop()
            await asyncio.gather(disp_task, return_exceptions=True)

        assert len(shipped) == 3
        max_fast = sink.env_max_quotas["fast_nothink"]  # ceil(4 * 1.25) = 5
        for counts in shipped:
            assert sum(counts.values()) == 16
            assert counts["fast_nothink"] <= max_fast
            assert counts["slow_think"] >= 16 - max_fast

    asyncio.run(run())
