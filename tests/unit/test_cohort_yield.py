import asyncio
import json
import sys
import uuid
from collections import Counter
from types import SimpleNamespace

import httpx
import pytest
import tomli_w
import verifiers.v1 as vf
from verifiers.v1.clients.config import TrainClientConfig

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.orchestrator.envs import TrainEnvs
from prime_rl.orchestrator.types import Rollout
from prime_rl.utils import cohort_yield
from prime_rl.utils.cohort_yield import Cohort, Journal, fixed_groups, stationary_status


@pytest.mark.parametrize(
    "missing", ["PRIME_RL_OBSERVATION_DIR", "PRIME_RL_OBSERVATION_REQUIRED", "PRIME_RL_OBSERVATION_ID"]
)
def test_calibration_requires_observation_identity_before_startup(tmp_path, monkeypatch, missing):
    from prime_rl.utils.rl_observation import ObservationError

    monkeypatch.setenv("PRIME_RL_OBSERVATION_DIR", str(tmp_path / "observation"))
    monkeypatch.setenv("PRIME_RL_OBSERVATION_ID", str(uuid.uuid4()))
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")
    monkeypatch.delenv(missing)
    with pytest.raises(ObservationError):
        asyncio.run(cohort_yield.calibrate(config(), plan(), tmp_path, {}))
    assert not list(tmp_path.iterdir())


class CpuPool:
    def __init__(self, fail=False):
        self.client = TrainClientConfig(base_url="http://unused-cpu-fixture/v1")
        self.fail = fail

    async def select_train_client(self, load):
        if self.fail:
            raise TimeoutError("native client selection timed out")
        return self.client


def config(names=("math",), *, batch_size=4, format_check=False):
    algo = {"type": "grpo"}
    if format_check:
        algo["think_format_penalty"] = {
            "mode": "think",
            "think_start_token_id": 18,
            "think_end_token_id": 17,
            "eos_token_ids": [4],
            "prefill_think": False,
            "require_non_empty_answer": True,
            "zero_reward_on_violation": True,
        }
    return OrchestratorConfig.model_validate(
        {
            "batch_size": batch_size,
            "group_size": 4,
            "max_inflight_rollouts": 8,
            "model": {"name": "cpu-parent"},
            "renderer": {"name": "default"},
            "algo": algo,
            "train": {"env": [{"id": "cpu-yield-fixture", "name": name} for name in names]},
            "pre_batch_filters": [{"type": "gibberish", "enforce": False}, {"type": "zero_advantage", "enforce": True}],
            "post_batch_filters": [{"type": "zero_advantage", "enforce": True}],
            "sample_mixer": {"enabled": True, "batch_slack": 0.0},
        }
    )


async def exercise(
    tmp_path, cfg, cohort, *, mode="mixed", failure=False, delay=0, late_failure=False, pool_failure=False
):
    pool = CpuPool(pool_failure)
    envs = TrainEnvs(cfg.train.env, policy_pool=pool, renderer_config=cfg.renderer)
    counts = Counter()
    clients = {}
    for env in envs:
        name = env.name
        env.sampling_args = {"temperature": 1.0}

        async def rollout(client, task_idx, model_name, cache_salt, *, name=name):
            assert model_name == "cpu-parent" and cache_salt == "0"
            clients.setdefault((name, task_idx), client)
            assert clients[(name, task_idx)] is client
            index = counts[(name, task_idx)]
            counts[(name, task_idx)] += 1
            await asyncio.sleep(max(delay, 0.05) if late_failure and task_idx > 0 else delay)
            if (failure or (late_failure and task_idx > 0)) and index == 0:
                raise RuntimeError("deliberate CPU provider failure")
            arm_mode = mode[name] if isinstance(mode, dict) else mode
            reward = 0.0 if arm_mode == "uniform" else float(index % 2)
            if arm_mode == "nonfinite":
                reward = float("nan")
            token_ids = [120_001, 10] if arm_mode != "bad_format" else [18, 10]
            return Rollout[vf.TaskData](
                task=vf.TraceTask(type="Task", data=vf.TaskData(idx=task_idx, prompt="CPU fixture")),
                nodes=[
                    vf.MessageNode(
                        message=vf.AssistantMessage(content="CPU output"),
                        sampled=True,
                        token_ids=token_ids,
                        mask=[True, True],
                        logprobs=[float("nan") if arm_mode == "nonfinite_logprob" else -20.0, -1.0],
                    )
                ],
                calls=[
                    vf.ModelCall(node=0, finish_reason="stop", usage=vf.Usage(prompt_tokens=1, completion_tokens=2))
                ],
                rewards={"answer": reward},
            )

        env.run_rollout = rollout
    journal = Journal(tmp_path / "events.jsonl")
    try:
        result = await fixed_groups(cfg, cohort, envs, pool, SimpleNamespace(vocab_size=128000), None, journal)
    finally:
        journal.stream.close()
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    return result, rows


def plan(names=("math",), *, required_batches=0, timeout=5):
    return Cohort.model_validate(
        {
            "groups": [{"env_name": name, "task_idx": 0} for name in names],
            "timeout_seconds": timeout,
            "min_usable_rollouts": {name: 4 for name in names},
            "min_distinct_tasks": {name: 1 for name in names},
            "required_batches": required_batches,
        }
    )


@pytest.mark.parametrize("mode,passes", [("mixed", True), ("uniform", False), ("bad_format", False)])
def test_actual_grpo_filters_keep_failed_yield_visible_without_a_batch(tmp_path, mode, passes):
    result, rows = asyncio.run(exercise(tmp_path, config(format_check=mode == "bad_format"), plan(), mode=mode))
    assert result["status"] == ("passed" if passes else "rejected")
    assert result["rollouts_received"] == 4 and result["groups_finished"] == 1
    group = next(row for row in rows if row["kind"] == "group_finalized")
    assert len([row for row in rows if row["kind"] == "arrival"]) == 4
    assert all(row["filters"][0]["name"] == "gibberish" for row in group["rollouts"])
    if mode != "bad_format":
        assert all(row["filters"][0]["detected"] for row in group["rollouts"])
    assert all(row["filters"][1]["name"] == "zero_advantage" for row in group["rollouts"])
    assert all(row["filters"][1]["detected"] is not passes for row in group["rollouts"])
    if mode == "bad_format":
        assert all(row["trace"]["metrics"]["reward_after_format"] == 0 for row in group["rollouts"])
        assert all(row["trace"]["metrics"]["think_format_valid"] == 0 for row in group["rollouts"])
    if not passes:
        assert result["batches"] == 0
        assert result["quota_complete_trainable_batches"] == 0


def test_native_mixer_assembles_two_exact_quota_batches_and_retains_filters(tmp_path):
    names = ("en", "fi")
    result, rows = asyncio.run(exercise(tmp_path, config(names), plan(names, required_batches=2)))
    assert result["status"] == "passed"
    assert result["quota_complete_trainable_batches"] == 2
    assert result["overflow_by_env"] == {}
    batches = [row for row in rows if row["kind"] == "batch"]
    assert len(batches) == 2
    assert all(row["trainable_by_env"] == {"en": 2, "fi": 2} for row in batches)
    assert all(row["base_quotas"] == {"en": 2, "fi": 2} for row in batches)
    assert all(
        any(item["phase"] == "post" for item in selected["filters"]) for row in batches for selected in row["selected"]
    )


def test_native_dispatcher_error_markers_cannot_be_counted_as_admission(tmp_path):
    result, rows = asyncio.run(exercise(tmp_path, config(), plan(), failure=True))
    assert result["status"] == "rejected" and result["native_errors"] == 1
    assert result["groups_finished"] == 1 and result["rollouts_received"] == 4
    arrivals = [row for row in rows if row["kind"] == "arrival"]
    assert len(arrivals) == 4
    assert any("deliberate CPU provider failure" in str(row["trace"]["errors"]) for row in arrivals)


def test_fixed_screen_preserves_eligible_yield_with_no_full_roster_batch(tmp_path):
    result, rows = asyncio.run(exercise(tmp_path, config(("math", "other")), plan()))
    assert result["status"] == "passed" and result["pre_batch_eligible_not_trained"] == {"math": 4}
    assert result["batches"] == 0 and result["overflow_by_env"] == {"math": 4}
    assert all(row["kind"] != "batch" for row in rows)


def test_postfilter_drops_cannot_qualify_a_complete_batch(tmp_path):
    raw = config().model_dump(mode="json")
    raw["post_batch_filters"] = [{"type": "gibberish", "enforce": True}]
    result, rows = asyncio.run(exercise(tmp_path, OrchestratorConfig.model_validate(raw), plan(required_batches=1)))
    assert result["status"] == "rejected" and result["pre_batch_eligible_not_trained"] == {"math": 4}
    batch = next(row for row in rows if row["kind"] == "batch")
    assert batch["selected_by_env"] == {"math": 4} and batch["trainable_by_env"] == {}
    assert not batch["quota_complete_trainable"] and batch["payload_samples"] == 0


def test_duplicate_tasks_retain_manifest_occurrence_identity(tmp_path):
    cohort = plan()
    cohort.groups *= 2
    result, rows = asyncio.run(exercise(tmp_path, config(), cohort))
    opened = [row for row in rows if row["kind"] == "group_opened"]
    assert result["status"] == "passed" and result["groups_finished"] == 2
    assert {row["cohort_index"] for row in opened} == {0, 1}
    assert len({row["group_id"] for row in opened}) == 2
    assert result["distinct_usable_tasks"] == {"math": [0]}


@pytest.mark.parametrize("late_failure", [False, True])
def test_quota_screen_stops_fresh_admission_but_finishes_admitted_groups(tmp_path, late_failure):
    raw = plan(required_batches=1).model_dump()
    raw["groups"] = [{"env_name": "math", "task_idx": i} for i in range(20)]
    result, rows = asyncio.run(exercise(tmp_path, config(), Cohort.model_validate(raw), late_failure=late_failure))
    assert result["status"] == ("rejected" if late_failure else "passed")
    assert result["targets_met"] and result["groups_unused"] > 0
    assert result["groups_finished"] == result["groups_admitted"]
    assert result["rollouts_received"] == result["rollouts_expected"]
    assert any(row["kind"] == "admission_targets_met" for row in rows)
    assert result["native_errors"] > 0 if late_failure else result["native_errors"] == 0
    remainder = next(row for row in rows if row["kind"] == "remaining")
    assert not remainder["opened_groups"] and not remainder["partial_sink_groups"]


@pytest.mark.parametrize("mode", ["nonfinite", "nonfinite_logprob"])
def test_nonfinite_native_rewards_or_sampled_logprobs_remain_visible_and_fail_admission(tmp_path, mode):
    result, rows = asyncio.run(exercise(tmp_path, config(), plan(), mode=mode))
    assert result["status"] == "rejected" and result["nonfinite_rollouts"] == 4
    assert result["pre_batch_eligible_not_trained"] == {}
    assert "non_finite" in json.dumps(rows, allow_nan=False)


def test_native_mixer_starvation_rejects_without_waiting_out_deadline(tmp_path):
    names = ("zero", "mixed")
    raw = plan(names, required_batches=2).model_dump()
    raw["groups"] = [{"env_name": name, "task_idx": i} for i in range(5) for name in names]
    result, rows = asyncio.run(
        exercise(tmp_path, config(names), Cohort.model_validate(raw), mode={"zero": "uniform", "mixed": "mixed"})
    )
    assert result["status"] == "rejected" and result["failure"] == "admission_starved"
    assert result["rollout_elapsed_seconds"] < 3 and result["groups_unused"] > 0
    assert result["batches"] == 0
    blocked = next(row for row in rows if row["kind"] == "admission_starved")
    assert blocked["occupancy"]["mixed"] >= blocked["caps"]["mixed"]
    assert blocked["occupancy"].get("zero", 0) == 0


def test_native_timeout_propagates_as_failure_instead_of_cohort_deadline(tmp_path):
    with pytest.raises(TimeoutError, match="native client selection"):
        asyncio.run(exercise(tmp_path, config(), plan(), pool_failure=True))
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert any(row["kind"] == "remaining" for row in rows)


def test_deadline_retains_opened_groups_and_never_claims_missing_yield(tmp_path):
    cfg = config()
    cfg.model.client.request_timeout_s = 9600
    cohort = plan(timeout=0.05)
    effective = cohort_yield.with_request_budget(cfg, cohort)
    assert effective.model.client.request_timeout_s == 0.05
    assert cfg.model.client.request_timeout_s == 9600
    result, rows = asyncio.run(exercise(tmp_path, effective, cohort, delay=60))
    assert result["status"] == "inconclusive" and result["failure"] == "cohort_deadline"
    assert result["rollouts_received"] == 0 and result["rollouts_expected"] == 4
    remainder = next(row for row in rows if row["kind"] == "remaining")
    assert len(remainder["opened_groups"]) == 1
    assert remainder["opened_groups"][0]["expected"] == 4


@pytest.mark.parametrize("explicit,expected", [(None, 9600), (120, 120), (10800, 9600)])
def test_cohort_supplies_http_budget_without_mutating_authored_config(explicit, expected):
    cfg = config()
    cfg.model.client.request_timeout_s = explicit
    effective = cohort_yield.with_request_budget(cfg, plan(timeout=9600))
    assert effective.model.client.request_timeout_s == expected
    assert cfg.model.client.request_timeout_s == explicit


@pytest.mark.parametrize(
    "change",
    [{"current_generation": 1}, {"engine_id": "new"}, {"state": "draining"}, {"transport": "nccl"}],
)
def test_stationary_policy_rejects_generation_engine_state_or_transport_change(change):
    original = {"engine_id": "same", "mode": "request_drain", "state": "open", "current_generation": 0}

    async def check():
        async with httpx.AsyncClient(
            base_url="http://native-policy",
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json={**original, **change})),
        ) as client:
            with pytest.raises(ValueError):
                await stationary_status(SimpleNamespace(admin_clients=[client]), [original])

    asyncio.run(check())


@pytest.mark.parametrize(
    "change",
    [
        {"required_batches": -1},
        {"timeout_seconds": float("inf")},
        {"min_usable_rollouts": {"foreign": 4}},
        {"min_distinct_tasks": {}},
        {"groups": []},
    ],
)
def test_invalid_admission_is_rejected_before_native_work(change):
    raw = plan().model_dump()
    raw.update(change)
    with pytest.raises(ValueError):
        Cohort.model_validate(raw)


@pytest.mark.parametrize("failure", [None, "parent_mutation", "cleanup_failure"])
@pytest.mark.parametrize("rollout_failure", [None, "cohort_deadline", "admission_starved"])
def test_cli_publishes_only_after_final_checks(tmp_path, monkeypatch, failure, rollout_failure):
    parent = tmp_path / "parent"
    parent.mkdir()
    shard = parent / "model.safetensors"
    shard.write_bytes(b"inventory-only test artifact")
    document = config().model_dump(mode="json", exclude_none=True)
    document["model"]["name"] = str(parent)
    orchestrator = tmp_path / "orchestrator.toml"
    orchestrator.write_text(tomli_w.dumps(document))
    cohort = tmp_path / "cohort.json"
    cohort.write_text(plan().model_dump_json())
    output = tmp_path / "result"
    rollout_status = {None: "passed", "cohort_deadline": "inconclusive", "admission_starved": "rejected"}[
        rollout_failure
    ]

    async def fake_calibration(config, plan, directory, report):
        # This test isolates receipt publication, not rollout execution or model loading.
        assert not (directory / "result.json").exists()
        assert config.model.client.request_timeout_s == plan.timeout_seconds
        inputs = json.loads((directory / "inputs.json").read_text())
        assert inputs["effective_config"]["model"]["client"]["request_timeout_s"] == plan.timeout_seconds
        report.update(status=rollout_status, failure=rollout_failure, cleanup_completed=failure != "cleanup_failure")
        if failure == "parent_mutation":
            shard.write_bytes(b"changed during calibration")
        if failure == "cleanup_failure":
            raise RuntimeError("deliberate cleanup failure")

    monkeypatch.setattr(cohort_yield, "calibrate", fake_calibration)
    monkeypatch.setattr(
        sys,
        "argv",
        ["cohort-yield", "--orchestrator", str(orchestrator), "--cohort", str(cohort), "--output", str(output)],
    )
    if failure:
        with pytest.raises((ValueError, RuntimeError)):
            cohort_yield.main()
    else:
        with pytest.raises(SystemExit) as stopped:
            cohort_yield.main()
        assert stopped.value.code == (2 if rollout_failure else 0)
    report = json.loads((output / "result.json").read_text())
    assert report["status"] == ("failed" if failure else rollout_status)
    assert report["cleanup_completed"] == (failure != "cleanup_failure")
    if failure:
        assert "Traceback" in report["command_failure"]
        assert report["failure"] == (rollout_failure or report["command_failure"])


@pytest.mark.parametrize(
    "mode",
    [
        "success",
        "deadline",
        "remote_deadline",
        "cancelled",
        "poisoned",
        "close_timeout",
        "ack_disabled",
        "ack_write_failure",
    ],
)
def test_calibration_settles_rollouts_then_closes_all_replicas_before_teardown(tmp_path, monkeypatch, mode):
    from prime_rl.utils import client as client_module
    from prime_rl.utils import rl_observation as obs

    observation = tmp_path / "observation"
    monkeypatch.setenv(obs.ENV, str(observation))
    monkeypatch.setenv(obs.ID_ENV, str(uuid.uuid4()))
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")

    events, active, counts = [], set(), Counter()
    remote_tasks = []
    started = asyncio.Event()
    identities = {host: str(uuid.uuid4()) for host in ("policy-a", "policy-b")}
    raw = config().model_dump(mode="json")
    raw["model"]["client"].update(
        base_url=[f"http://{host}:8000/v1" for host in identities],
        skip_model_check=True,
        weight_update_consistency="request_drain",
        request_drain_replicas=2,
        request_drain_timeout_s=0.05,
    )
    cfg = OrchestratorConfig.model_validate(raw)
    cohort = plan(timeout=0.05 if mode in {"deadline", "remote_deadline"} else 5)

    class AdminTransport(httpx.MockTransport):
        async def aclose(self):
            events.append("admin_closed")

    async def admin(request):
        host = request.url.host
        if request.url.path == "/health":
            return httpx.Response(200)
        poisoned = mode == "poisoned" and bool(counts) and host == "policy-a"
        if request.url.path == "/consistent/status":
            events.append("status")
            return httpx.Response(
                200,
                json={
                    "engine_id": identities[host],
                    "mode": "request_drain",
                    "state": "poisoned" if poisoned else "open",
                    "current_generation": 0,
                },
            )
        assert request.url.path == "/consistent/close"
        assert not active, "Policy closed while rollout tasks were still active"
        events.append("close:" + host)
        if mode == "remote_deadline":
            assert any(not task.done() for task in remote_tasks)
            await asyncio.sleep(60)
        if poisoned:
            return httpx.Response(503, json={"error": "deliberately poisoned engine"})
        if mode == "close_timeout" and host == "policy-a":
            await asyncio.sleep(60)
        if mode == "ack_disabled":
            monkeypatch.delenv(obs.ENV, raising=False)
        elif mode == "ack_write_failure":
            blocked = tmp_path / "blocked-journal"
            blocked.write_text("CPU fixture")
            monkeypatch.setenv(obs.ENV, str(blocked))
        return httpx.Response(
            200,
            json={
                **json.loads(request.content),
                "mode": "request_drain",
                "status": "closed",
                "generation": 0,
                "closure_receipt": ("a" if host == "policy-a" else "b") * 64,
            },
        )

    def admin_clients(client_config):
        return [
            httpx.AsyncClient(base_url=f"http://{host}:8000", transport=AdminTransport(admin)) for host in identities
        ]

    async def setup_pool(*, config, tokenizer):
        return None, client_module.StaticInferencePool(
            config.model.client, config.model.name, train_client_type="renderer"
        )

    async def start_envs(envs, *args):
        for env in envs:
            env.num_tasks = 1
            env.sampling_args = {"temperature": 1.0}

            async def rollout(client, task_idx, model_name, cache_salt):
                task = asyncio.current_task()
                active.add(task)
                started.set()
                index = counts[task_idx]
                counts[task_idx] += 1
                try:
                    if mode == "remote_deadline":
                        # Models env-server work surviving cancellation of its caller.
                        remote = asyncio.create_task(asyncio.sleep(60))
                        remote_tasks.append(remote)
                        await asyncio.shield(remote)
                    await asyncio.sleep(60 if mode in {"deadline", "cancelled"} else 0)
                    return Rollout[vf.TaskData](
                        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=task_idx, prompt="CPU fixture")),
                        nodes=[
                            vf.MessageNode(
                                message=vf.AssistantMessage(content="CPU output"),
                                sampled=True,
                                token_ids=[120_001, 10],
                                mask=[True, True],
                                logprobs=[-20.0, -1.0],
                            )
                        ],
                        calls=[
                            vf.ModelCall(
                                node=0, finish_reason="stop", usage=vf.Usage(prompt_tokens=1, completion_tokens=2)
                            )
                        ],
                        rewards={"answer": float(index % 2)},
                    )
                finally:
                    active.remove(task)
                    events.append("rollout_settled")

            env.run_rollout = rollout

    close_envs = TrainEnvs.close

    async def close(envs):
        events.append("envs_closed")
        for task in remote_tasks:
            task.cancel()
        await asyncio.gather(*remote_tasks, return_exceptions=True)
        await close_envs(envs)

    monkeypatch.setattr(client_module, "setup_admin_clients", admin_clients)
    monkeypatch.setattr(cohort_yield, "setup_tokenizer", lambda _: SimpleNamespace(vocab_size=128000))
    monkeypatch.setattr(cohort_yield, "setup_policy_inference_pool", setup_pool)
    monkeypatch.setattr(TrainEnvs, "start", start_envs)
    monkeypatch.setattr(TrainEnvs, "close", close)
    report = {}

    async def run():
        task = asyncio.create_task(cohort_yield.calibrate(cfg, cohort, tmp_path, report))
        if mode == "cancelled":
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
        if mode in {"cancelled", "poisoned", "close_timeout", "remote_deadline", "ack_disabled", "ack_write_failure"}:
            with pytest.raises((asyncio.CancelledError, BaseExceptionGroup)):
                await task
        else:
            await task

    asyncio.run(run())
    assert not active
    close_indices = [events.index("close:" + host) for host in identities]
    assert len([event for event in events if event.startswith("close:")]) == 2
    assert max(i for i, event in enumerate(events) if event == "rollout_settled") < min(close_indices)
    assert max(close_indices) < min(i for i, event in enumerate(events) if event.endswith("closed"))
    assert events.count("admin_closed") == 2 and "envs_closed" in events
    assert report["policy_request_timeout_s"] == cohort.timeout_seconds
    assert report["policy_closure_timeout_s"] == 0.05
    assert all(task.done() for task in remote_tasks)
    if mode in {"ack_disabled", "ack_write_failure"}:
        assert report["status"] == "failed" and not report["cleanup_completed"]
        assert "policy_closure_failure" in report
        assert len(report["policy_closure"]["engines"]) == 2
        assert report["policy_closure_acknowledgements"] == []
    elif mode in {"poisoned", "close_timeout", "remote_deadline"}:
        assert report["status"] == "failed" and not report["cleanup_completed"]
        assert "policy_closure_failure" in report and "policy_closure" not in report
        if mode == "poisoned":
            assert "Calibration needs fresh generation-zero" in report["failure"]
        if mode == "remote_deadline":
            assert report["failure"] == "cohort_deadline"
    else:
        assert report["cleanup_completed"]
        assert len(report["policy_closure"]["engines"]) == 2
        assert {receipt["engine_id"] for receipt in report["policy_closure"]["engines"]} == set(identities.values())
        acknowledgements = obs.read_journals(observation)
        assert len(acknowledgements) == len(report["policy_closure_acknowledgements"]) == 2
        expected = {
            closure["engine_id"]: {
                key: closure[key] for key in ("engine_id", "close_id", "generation", "closure_receipt")
            }
            for closure in report["policy_closure"]["engines"]
        }
        assert all(row["event"] == "request_consistency_close_acknowledged" for row in acknowledgements)
        assert {row["payload"]["engine_id"]: row["payload"] for row in acknowledgements} == expected
        assert {row["receipt"] for row in acknowledgements} == {
            row["receipt"] for row in report["policy_closure_acknowledgements"]
        }
        assert report["status"] == {"success": "passed", "deadline": "inconclusive", "cancelled": "failed"}[mode]
        if mode != "cancelled":
            assert all(state["state"] == "open" for state in report["policy_after"])
