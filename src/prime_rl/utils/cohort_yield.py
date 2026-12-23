"""Measure fixed-cohort native rollout yield without a trainer or weight updates."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
import tomllib
import traceback
from collections import Counter, defaultdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.orchestrator.dispatcher import RolloutDispatcher
from prime_rl.orchestrator.envs import TrainEnvs, _finish_cleanup
from prime_rl.orchestrator.filters import setup_filters
from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.orchestrator.train_source import TrainSource, validate_exclude_tasks
from prime_rl.orchestrator.types import Policy
from prime_rl.orchestrator.utils import setup_policy_inference_pool
from prime_rl.trainer.tokenizer import setup_tokenizer
from prime_rl.utils.prepare_components import _unique_object, bind
from prime_rl.utils.rl_observation import (
    audit,
    checkpoint_manifest,
    emit,
    file_identity,
    require_request_consistency_observation,
    unchanged_manifest,
)
from prime_rl.utils.run_prepared import source_inventory


class Group(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    env_name: str = Field(min_length=1)
    task_idx: int = Field(ge=0)


class Cohort(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    groups: list[Group] = Field(min_length=1)
    timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    min_usable_rollouts: dict[str, int] = Field(default_factory=dict)
    min_distinct_tasks: dict[str, int] = Field(default_factory=dict)
    required_batches: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def admission(self):
        names = {group.env_name for group in self.groups}
        if self.min_usable_rollouts.keys() != self.min_distinct_tasks.keys():
            raise ValueError("Supply both usable-rollout and distinct-task targets for each screened arm")
        for targets in (self.min_usable_rollouts, self.min_distinct_tasks):
            if not targets.keys() <= names or any(type(v) is not int or v < 1 for v in targets.values()):
                raise ValueError("Admission targets must be positive integers for scheduled arms")
        if not self.min_usable_rollouts and not self.required_batches:
            raise ValueError("Author at least one group-yield or complete-batch admission target")
        return self


def with_request_budget(config, cohort):
    """Keep the serving transport inside the authored cohort budget."""
    result = config.model_copy(deep=True)
    requested = result.model.client.request_timeout_s
    result.model.client.request_timeout_s = min(
        cohort.timeout_seconds, requested if requested is not None else cohort.timeout_seconds
    )
    return result


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return {"non_finite": repr(value)}
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


class Journal:
    def __init__(self, path: Path):
        self.stream = path.open("x", buffering=1)

    def write(self, kind, **data):
        self.stream.write(
            json.dumps(json_safe({"kind": kind, "monotonic": time.monotonic(), **data}), allow_nan=False) + "\n"
        )


class FixedSource:
    """Finite input adapter; native dispatch still owns clients and rollout permits."""

    def __init__(self, cohort, envs):
        self.remaining = list(enumerate(cohort.groups))
        self.envs = envs
        self.last_index = None
        self.paused = False

    def next_offset(self, available_permits, eligible_envs=None):
        if self.paused:
            return None
        for offset, (index, group) in enumerate(self.remaining):
            env = self.envs.get(group.env_name)
            cost = env.config.group_size if env.requires_group_scoring else 1
            if cost > available_permits or (eligible_envs is not None and group.env_name not in eligible_envs):
                continue
            return offset
        return None

    def next_example(self, available_permits, eligible_envs=None):
        offset = self.next_offset(available_permits, eligible_envs)
        if offset is None:
            return None
        index, group = self.remaining.pop(offset)
        self.last_index = index
        return group.model_dump()


class ObservedDispatcher(RolloutDispatcher):
    def __init__(self, *, journal, **kwargs):
        super().__init__(**kwargs)
        self.journal = journal
        self.plan_index_by_state = {}
        self.plan_index_by_group = {}

    def next_fresh_group(self, kind, envs):
        group = super().next_fresh_group(kind, envs)
        if group is not None:
            self.plan_index_by_state[id(group)] = self.train_source.last_index
        return group

    async def schedule_group_rollout(self, group_id, group):
        if group_id not in self.plan_index_by_group:
            index = self.plan_index_by_state[id(group)]
            self.plan_index_by_group[group_id] = index
            self.journal.write(
                "group_opened",
                cohort_index=index,
                group_id=str(group_id),
                env_name=group.env_name,
                task_idx=group.task_idx,
                expected_rollouts=group.target_rollouts,
            )
        return await super().schedule_group_rollout(group_id, group)


class ObservedFilter:
    def __init__(self, inner, phase, observations):
        self.inner, self.phase, self.observations = inner, phase, observations
        self.name, self.enforce = inner.name, inner.enforce

    def check(self, rollout):
        result = self.inner.check(rollout)
        self.observations[rollout.id].append(
            {"phase": self.phase, "name": self.name, "enforce": self.enforce, "detected": result.detected}
        )
        return result


def finite_signal(rollout):
    values = [rollout.reward, *(rollout.advantages or [])]
    return all(math.isfinite(value) for value in values) and all(
        math.isfinite(logprob)
        for sample in rollout.samples
        for logprob, sampled in zip(sample.logprobs, sample.mask, strict=True)
        if sampled
    )


def has_signal(rollout):
    return bool(rollout.samples) and rollout.is_trainable and finite_signal(rollout)


def targets_met(sink, cohort):
    return (
        all(sink.usable[name] >= value for name, value in cohort.min_usable_rollouts.items())
        and all(len(sink.distinct[name]) >= value for name, value in cohort.min_distinct_tasks.items())
        and sum(batch["quota_complete_trainable"] for batch in sink.batches) >= cohort.required_batches
    )


class ObservedSink(TrainSink):
    def __init__(self, *, journal, **kwargs):
        self.journal = journal
        self.filter_observations = defaultdict(list)
        for phase, argument in (("pre", "pre_filters"), ("post", "post_filters")):
            kwargs[argument] = [ObservedFilter(item, phase, self.filter_observations) for item in kwargs[argument]]
        super().__init__(**kwargs)
        self.groups_finished = 0
        self.rollouts_received = 0
        self.errors = 0
        self.nonfinite = 0
        self.usable = Counter()
        self.distinct = defaultdict(set)
        self.batches = []

    async def process_rollout(self, rollout):
        self.rollouts_received += 1
        self.journal.write(
            "arrival",
            group_id=str(rollout.group_id),
            env_name=rollout.env_name,
            task_idx=rollout.task.data.idx,
            trace=rollout.model_dump(mode="json"),
        )
        await super().process_rollout(rollout)

    async def process_group(self, group_id):
        group = list(self.pending_groups[group_id])
        await super().process_group(group_id)
        pending_ids = {r.id for r in self.pending_batch}
        rows = []
        for rollout in group:
            self.errors += int(rollout.has_error)
            self.nonfinite += int(not finite_signal(rollout))
            usable = rollout.id in pending_ids and has_signal(rollout)
            if usable:
                self.usable[rollout.env_name] += 1
                self.distinct[rollout.env_name].add(rollout.task.data.idx)
            rows.append(
                {
                    "trace": rollout.model_dump(mode="json"),
                    "pre_batch_eligible_not_trained": usable,
                    "advantages": rollout.advantages,
                    "filters": list(self.filter_observations[rollout.id]),
                    "sample_count": len(rollout.samples),
                }
            )
        self.groups_finished += 1
        self.journal.write(
            "group_finalized",
            group_id=str(group_id),
            env_name=group[0].env_name,
            task_idx=group[0].task.data.idx,
            rollouts=rows,
            pending_by_env=self.pending_batch_by_env(),
        )

    def process_batch(self):
        before = list(self.pending_batch)
        result = super().process_batch()
        remaining = {r.id for r in self.pending_batch}
        selected = [r for r in before if r.id not in remaining]
        trainable = [r for r in selected if not r.is_filtered and has_signal(r)]
        counts = Counter(r.env_name for r in trainable)
        complete = len(trainable) == self.batch_size
        if self.mixer_enabled:
            complete = complete and all(counts.get(name, 0) >= quota for name, quota in self.env_base_quotas.items())
        record = {
            "index": len(self.batches),
            "quota_complete_trainable": complete,
            "base_quotas": self.env_base_quotas,
            "selected_by_env": dict(Counter(r.env_name for r in selected)),
            "trainable_by_env": dict(counts),
            "payload_samples": len(result.samples),
            "selected": [
                {
                    "trace_id": r.id,
                    "group_id": str(r.group_id),
                    "env_name": r.env_name,
                    "task_idx": r.task.data.idx,
                    "filtered": r.is_filtered,
                    "filters": self.filter_observations[r.id],
                }
                for r in selected
            ],
        }
        self.batches.append(record)
        self.journal.write("batch", **record)
        return result


async def fixed_groups(config, cohort, envs, pool, tokenizer, renderer, journal):
    started = time.monotonic()
    source = FixedSource(cohort, envs)
    sink = ObservedSink(
        journal=journal,
        config=config,
        tokenizer=tokenizer,
        train_envs=envs,
        mm_token_type_ids_mapping=getattr(renderer, "mm_token_type_id_map", None) or None,
        batch_size=config.batch_size,
        token_batch_size=None,
        pre_filters=setup_filters(config.pre_batch_filters, tokenizer.vocab_size, kind="pre-batch"),
        post_filters=setup_filters(config.post_batch_filters, tokenizer.vocab_size, kind="post-batch"),
    )
    dispatcher = ObservedDispatcher(
        journal=journal,
        train_envs=envs,
        eval_envs=None,
        train_source=source,
        eval_source=None,
        policy_pool=pool,
        policy=Policy(model_name=config.model.name),
        max_inflight_rollouts=config.max_inflight_rollouts,
        tasks_per_minute=config.tasks_per_minute,
        max_off_policy_steps=config.max_off_policy_steps,
        sample_mixer=config.sample_mixer if cohort.required_batches else None,
        batch_size=config.batch_size,
        pending_by_env_fn=sink.buffered_and_pending_by_env,
    )
    budget = sum(envs.get(group.env_name).config.group_size for group in cohort.groups)
    expected = budget
    producer = asyncio.create_task(dispatcher.start())
    failure = None
    try:
        async with asyncio.timeout(cohort.timeout_seconds) as deadline:
            while sink.rollouts_received < expected:
                if producer.done():
                    producer.result()
                    raise RuntimeError("Native dispatcher stopped before the fixed cohort completed")
                if (
                    source.remaining
                    and not source.paused
                    and not dispatcher.inflight
                    and not dispatcher.groups
                    and dispatcher.out_q.empty()
                    and not sink.pending_groups
                    and source.next_offset(dispatcher.available_permits, dispatcher._eligible_train_envs()) is None
                ):
                    failure = "admission_starved"
                    journal.write(
                        "admission_starved",
                        occupancy=sink.buffered_and_pending_by_env(),
                        caps=dispatcher.env_inflight_caps,
                        available_permits=dispatcher.available_permits,
                    )
                    break
                try:
                    rollout = await asyncio.wait_for(dispatcher.out_q.get(), timeout=0.5)
                except TimeoutError:
                    continue
                await sink.add(rollout)
                while sink.usable_progress() >= config.batch_size:
                    sink.process_batch()
                if cohort.required_batches and not source.paused and targets_met(sink, cohort):
                    source.paused = True
                    expected = budget - sum(envs.get(group.env_name).config.group_size for _, group in source.remaining)
                    journal.write("admission_targets_met", groups_admitted=len(cohort.groups) - len(source.remaining))
    except TimeoutError:
        if not deadline.expired():
            raise
        failure = "cohort_deadline"
    finally:
        journal.write(
            "remaining",
            unstarted=[{"cohort_index": i, **g.model_dump()} for i, g in source.remaining],
            opened_groups=[
                {
                    "group_id": str(gid),
                    "cohort_index": dispatcher.plan_index_by_group[gid],
                    "emitted": group.emitted,
                    "expected": group.target_rollouts,
                }
                for gid, group in dispatcher.groups.items()
            ],
            partial_sink_groups={str(gid): [r.id for r in rows] for gid, rows in sink.pending_groups.items()},
        )

        async def stop_dispatcher():
            try:
                await dispatcher.stop()
            finally:
                producer.cancel()
                outcomes = await asyncio.gather(producer, return_exceptions=True)
                for outcome in outcomes:
                    if isinstance(outcome, BaseException) and not isinstance(outcome, asyncio.CancelledError):
                        raise outcome

        try:
            await _finish_cleanup(stop_dispatcher())
        finally:
            while not dispatcher.out_q.empty():
                rollout = dispatcher.out_q.get_nowait()
                journal.write("unconsumed_arrival", trace=rollout.model_dump(mode="json"))
    admitted = len(cohort.groups) - len(source.remaining)
    good_batches = sum(batch["quota_complete_trainable"] for batch in sink.batches)
    complete = sink.groups_finished == admitted and sink.rollouts_received == expected
    return {
        "status": "inconclusive"
        if failure == "cohort_deadline"
        else "passed"
        if complete and targets_met(sink, cohort) and not sink.errors and not sink.nonfinite
        else "rejected",
        "failure": failure,
        "groups_finished": sink.groups_finished,
        "groups_admitted": admitted,
        "groups_budget": len(cohort.groups),
        "groups_unused": len(source.remaining),
        "rollouts_received": sink.rollouts_received,
        "rollouts_expected": expected,
        "rollouts_budget": budget,
        "native_errors": sink.errors,
        "nonfinite_rollouts": sink.nonfinite,
        "pre_batch_eligible_not_trained": dict(sink.usable),
        "distinct_usable_tasks": {name: sorted(values) for name, values in sink.distinct.items()},
        "quota_complete_trainable_batches": good_batches,
        "batches": len(sink.batches),
        "overflow_by_env": sink.pending_batch_by_env(),
        "targets_met": targets_met(sink, cohort),
        "rollout_elapsed_seconds": time.monotonic() - started,
    }


async def stationary_status(pool, previous=None):
    result = []
    for client in pool.admin_clients:
        response = await client.get("/consistent/status", timeout=30.0)
        response.raise_for_status()
        state = response.json()
        if (
            state.get("mode") != "request_drain"
            or state.get("transport", "filesystem") != "filesystem"
            or state.get("state") != "open"
            or state.get("current_generation") != 0
            or state.get("error")
            or not isinstance(state.get("engine_id"), str)
            or not state["engine_id"]
        ):
            raise ValueError("Calibration needs fresh generation-zero filesystem/request_drain policy engines")
        result.append(state)
    if not result or len({row["engine_id"] for row in result}) != len(result):
        raise ValueError("Calibration needs distinct owned policy engines")
    if previous is not None and [row["engine_id"] for row in result] != [row["engine_id"] for row in previous]:
        raise ValueError("Policy engine lifetime changed during calibration")
    return result


async def close_policy_with_acknowledgements(pool, timeout_s, report):
    """Retain the native close response and durably acknowledge every policy engine."""
    closure = report["policy_closure"] = await pool.close_policy_requests(timeout_s)
    acknowledgements = report["policy_closure_acknowledgements"] = []
    for engine in closure.get("engines", [closure]):
        receipt = audit(
            lambda: emit(
                "request_consistency_close_acknowledged",
                _durable=True,
                **{key: engine[key] for key in ("engine_id", "close_id", "generation", "closure_receipt")},
            )
        )
        if not isinstance(receipt, str):
            raise RuntimeError("Request-consistent closure lacks its durable cohort acknowledgement")
        acknowledgements.append({"engine_id": engine["engine_id"], "receipt": receipt})


def validate_cohort(config, cohort):
    """Reject unsupported cohort/config combinations before starting services."""
    if config.batch_size is None or config.token_batch_size is not None:
        raise ValueError("Fixed-cohort calibration currently requires rollout-count batching")
    if config.weight_broadcast.type != "filesystem" or config.model.client.weight_update_consistency != "request_drain":
        raise ValueError(
            "Author a filesystem/request_drain calibration config; this command does not qualify NCCL updates"
        )
    if any(env.algo.type != "grpo" or env.algo.sampling.source != "policy" for env in config.train.env):
        raise ValueError("Fixed-cohort calibration currently supports policy-sampled GRPO environments")
    roster = {env.resolved_name for env in config.train.env}
    planned = {group.env_name for group in cohort.groups}
    if not planned <= roster or (cohort.required_batches and planned != roster):
        raise ValueError("Unknown cohort arm, or incomplete roster for quota-batch calibration")


async def calibrate(config, cohort, output, report):
    require_request_consistency_observation()
    config = with_request_budget(config, cohort)
    report["policy_request_timeout_s"] = config.model.client.request_timeout_s
    validate_cohort(config, cohort)
    journal = Journal(output / "events.jsonl")
    envs = pool = None
    try:
        tokenizer = setup_tokenizer(config.tokenizer)
        renderer, pool = await setup_policy_inference_pool(config=config, tokenizer=tokenizer)
        envs = TrainEnvs(config.train.env, policy_pool=pool, renderer_config=config.renderer)
        await pool.wait_for_ready(config.model.name)
        report["policy_before"] = await stationary_status(pool)
        await envs.start(output / "envs", config.log.vf_level, config.log.json_logging)
        excluded = validate_exclude_tasks(config.exclude_tasks_path) if config.exclude_tasks_path else {}
        ordinary = TrainSource(envs, seed=config.seed, exclude_tasks=excluded)
        available_by_env = {
            name: None if examples is None else {row["task_idx"] for row in examples}
            for name, examples in ordinary.examples.items()
        }
        for group in cohort.groups:
            available = available_by_env[group.env_name]
            if available is None or group.task_idx not in available:
                raise ValueError(f"Fixed task is outside the native first-epoch task pool: {group}")
        report["first_epoch_task_counts"] = {
            name: None if examples is None else len(examples) for name, examples in available_by_env.items()
        }
        await asyncio.gather(*(env.sampler.setup() for env in envs), *(env.algorithm.setup() for env in envs))
        report.update(await fixed_groups(config, cohort, envs, pool, tokenizer, renderer, journal))
        report["policy_after"] = await stationary_status(pool, report["policy_before"])
    except BaseException:
        report["status"] = "failed"
        report["failure"] = traceback.format_exc()
        raise
    finally:

        async def cleanup():
            errors = []
            if pool is not None:
                report["policy_closure_timeout_s"] = config.model.client.request_drain_timeout_s
                try:
                    await close_policy_with_acknowledgements(pool, config.model.client.request_drain_timeout_s, report)
                except BaseException as error:
                    errors.append(error)
                    report["policy_closure_failure"] = traceback.format_exc()
            actions = ([envs.close()] if envs is not None else []) + ([pool.stop()] if pool is not None else [])
            if pool is not None:
                actions.extend(client.aclose() for client in pool.admin_clients)
            results = await asyncio.gather(*actions, return_exceptions=True)
            errors.extend(value for value in results if isinstance(value, BaseException))
            report["cleanup_completed"] = not errors
            if errors:
                report["status"] = "failed"
                report["cleanup_errors"] = [repr(error) for error in errors]
                raise BaseExceptionGroup("Calibration cleanup failed", errors)

        try:
            await _finish_cleanup(cleanup())
        except BaseException:
            report["status"] = "failed"
            report["cleanup_failure"] = traceback.format_exc()
            raise
        finally:
            journal.stream.close()
            report["events"] = file_identity(output / "events.jsonl")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orchestrator", type=Path, required=True)
    parser.add_argument("--bindings", type=Path)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = json.loads(args.bindings.read_text(), object_pairs_hook=_unique_object) if args.bindings else {}
    document, used = bind(tomllib.loads(args.orchestrator.read_text()), values)
    config = OrchestratorConfig.model_validate(document)
    cohort = Cohort.model_validate(json.loads(args.cohort.read_text(), object_pairs_hook=_unique_object))
    config = with_request_budget(config, cohort)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "status": "failed",
        "cleanup_completed": False,
        "scope": "Fixed-cohort native GRPO group yield; no optimizer, weight updates, numerical or learning qualification.",
        "dispatch_mixer_caps": bool(cohort.required_batches),
        "eligible_scope": "finite reward, advantages and sampled logprobs; nonzero-advantage payload surviving native pre-batch filters; never trained",
        "post_filter_scope": "actual native quota batches only",
        "policy_transport_evidence": (
            "Native status omits transport for filesystem; serving config and ownership are caller-supplied evidence."
        ),
    }
    try:
        packages = {}
        for name in ("prime-rl", "verifiers", "torch", "transformers", "vllm", "renderers"):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                packages[name] = None
        pinned_files = {"orchestrator": args.orchestrator, "cohort": args.cohort}
        if args.bindings:
            pinned_files["bindings"] = args.bindings
        inputs = {
            "source": source_inventory(),
            "python": sys.executable,
            "packages": packages,
            "parent": checkpoint_manifest(config.model.name),
            "files": {name: file_identity(path) for name, path in pinned_files.items()},
            "bound_names": sorted(used),
            "effective_config": config.model_dump(mode="json"),
            "plan": cohort.model_dump(mode="json"),
        }
        (args.output / "inputs.json").write_text(json.dumps(inputs, indent=2, allow_nan=False) + "\n")
        asyncio.run(calibrate(config, cohort, args.output, report))
        if source_inventory() != inputs["source"]:
            raise ValueError("Native source changed during calibration")
        unchanged_manifest(inputs["parent"])
        if {name: file_identity(path) for name, path in pinned_files.items()} != inputs["files"]:
            raise ValueError("Authored calibration input changed during calibration")
    except BaseException:
        report["status"] = "failed"
        report["command_failure"] = traceback.format_exc()
        if not report.get("failure"):
            report["failure"] = report["command_failure"]
        raise
    finally:
        with (args.output / "result.json").open("x") as stream:
            stream.write(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": report["status"], "result": str(args.output / "result.json")}))
    raise SystemExit(0 if report["status"] == "passed" else 2)


if __name__ == "__main__":
    main()
