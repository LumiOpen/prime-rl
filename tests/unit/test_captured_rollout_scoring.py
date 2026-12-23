"""CPU contracts for captured scoring; numerical GPU qualification is separate."""

import asyncio
import copy
import json
import os
import subprocess
import sys
import uuid
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import verifiers.v1 as vf

from prime_rl.orchestrator.types import Rollout
from prime_rl.trainer.batch import prepare_batch
from prime_rl.trainer.rl.token_export import TokenExporter
from prime_rl.utils import rl_observation as obs
from prime_rl.utils.captured_rollout_compare import conventions, load_checker, trainer_records
from prime_rl.utils.captured_rollout_data import (
    captured_groups,
    checkpoint_identity,
    load_capture,
    stationary_requests,
    trace_sample,
)
from prime_rl.utils.captured_rollout_scoring import native_configs, prepare, training_samples, unchanged
from prime_rl.utils.sampling_evidence import SAMPLING_FIELDS, resolved_sampling
from tests.unit.test_native_bf16 import completion_rows, configs


def trace(identity="case", completion=7):
    return Rollout[vf.TaskData](
        id=identity,
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="CPU fixture")),
        nodes=[
            vf.MessageNode(
                message=vf.AssistantMessage(content="fixture"),
                sampled=True,
                token_ids=[1, 2] + [3] * completion,
                mask=[False, False] + [True] * completion,
                logprobs=[-1.00000001] * completion,
            )
        ],
        calls=[vf.ModelCall(node=0, sampling=vf.Sampling(temperature=1.0, max_tokens=32768), finish_reason="stop")],
        rewards={"answer": 0.0},
    ).model_dump(mode="json")


def population(groups=2, completion=7):
    plan = [{"env_name": "math", "task_idx": index} for index in range(groups)]
    inputs = {
        "plan": {"groups": plan},
        "effective_config": {"seq_len": 32768, "group_size": 4, "train": {"env": [{"name": "math", "group_size": 4}]}},
    }
    events = []
    for index, group in enumerate(plan):
        common = {"group_id": str(index), **group}
        events.append({"kind": "group_opened", "cohort_index": index, "expected_rollouts": 4, **common})
        raw = [trace(f"case-{index}-{n}", completion=completion) for n in range(4)]
        for row in raw:
            row["task"]["data"]["idx"] = index
            events.append({"kind": "arrival", "trace": row, **common})
        events.append(
            {
                "kind": "group_finalized",
                "rollouts": [{"trace": copy.deepcopy(row), "pre_batch_eligible": False} for row in raw],
                **common,
            }
        )
    return inputs, events


def settings():
    values = dict.fromkeys(SAMPLING_FIELDS)
    values.update(
        temperature=1.0,
        top_k=-1,
        top_p=1.0,
        min_p=0.0,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        min_tokens=0,
        n=1,
        logprobs=1,
        max_tokens=32768,
        ignore_eos=False,
        stop=[],
        stop_token_ids=[4],
    )
    return values


def test_short_prompt_long_actual_completion_keeps_every_original_token():
    raw = trace(completion=24000)
    sample = trace_sample(raw)
    assert sample.token_ids == raw["nodes"][0]["token_ids"]
    assert sample.mask == raw["nodes"][0]["mask"]
    assert sample.logprobs == [0.0, 0.0] + raw["nodes"][0]["logprobs"]
    assert len(sample.token_ids) == 24002


@pytest.mark.parametrize("fault", ["missing_logprob", "extra_logprob", "nonfinite", "integer_mask", "negative_token"])
def test_corrupt_trace_is_rejected_before_native_zero_fill(fault):
    raw = trace()
    node = raw["nodes"][0]
    if fault == "missing_logprob":
        node["logprobs"].pop()
    elif fault == "extra_logprob":
        node["logprobs"].append(-1)
    elif fault == "nonfinite":
        node["logprobs"][0] = float("nan")
    elif fault == "integer_mask":
        node["mask"][0] = 0
    else:
        node["token_ids"][0] = -1
    with pytest.raises(ValueError):
        trace_sample(raw)


def test_complete_population_retains_zero_reward_and_identical_repeated_samples():
    inputs, events = population()
    groups = captured_groups(inputs, events)
    cases = [case for group in groups for case in group["cases"]]
    assert len(cases) == 8 and len({case["case_id"] for case in cases}) == 8
    assert len({case["sample"]["sample_sha256"] for case in cases}) == 1


@pytest.mark.parametrize(
    "fault", ["missing_group", "wrong_size", "duplicate_case", "changed_final_tokens", "unconsumed"]
)
def test_population_never_selects_a_convenient_subset(fault):
    inputs, events = population()
    if fault == "missing_group":
        events = events[:6]
    elif fault == "wrong_size":
        events[0]["expected_rollouts"] = 3
    elif fault == "duplicate_case":
        events[2]["trace"]["id"] = events[1]["trace"]["id"]
    elif fault == "changed_final_tokens":
        events[5]["rollouts"][0]["trace"]["nodes"][0]["token_ids"][-1] += 1
    else:
        events.append({"kind": "unconsumed_arrival"})
    with pytest.raises(ValueError):
        captured_groups(inputs, events)


def test_checkpoint_content_survives_relocation_but_not_changed_bytes():
    manifest = {
        "directory": "/old",
        "files": {"config.json": {"sha256": "a" * 64, "bytes": 100, "stat": [1, 2, 100, 4, 5]}},
    }
    relocated = copy.deepcopy(manifest)
    relocated["directory"] = "/new"
    relocated["files"]["config.json"]["stat"] = [9, 8, 100, 7, 6]
    assert checkpoint_identity(manifest) == checkpoint_identity(relocated)
    relocated["content_sha256"] = checkpoint_identity(manifest)
    relocated["files"]["config.json"]["sha256"] = "b" * 64
    with pytest.raises(ValueError, match="inconsistent"):
        checkpoint_identity(relocated)


def test_native_single_batch_packs_all_64_long_cases_without_truncation(monkeypatch):
    monkeypatch.delenv(obs.ENV, raising=False)
    inputs, events = population(groups=16, completion=24000)
    cases = [case for group in captured_groups(inputs, events) for case in group["cases"]]
    samples = training_samples(cases)
    packed = prepare_batch(
        samples,
        seq_len=32768,
        num_train_workers=4,
        idxs=[0] * 64,
        num_loras=1,
        bin_cost=lambda lengths: sum(n * n for n in lengths),
        pad_to_multiple_of=256,
    )
    assert [len(rank) for rank in packed] == [16] * 4
    originals = {case["case_id"]: case for case in cases}
    seen = Counter()
    for rank in packed:
        for batch in rank:
            start = 0
            for length in batch.sequence_lengths:
                end = start + length
                while end > start and batch.env_names[end - 1] == "":
                    end -= 1
                name = batch.env_names[start]
                case = originals[name]
                assert batch.input_ids[start:end] == case["token_ids"]
                assert batch.loss_mask[start:end] == case["loss_mask"]
                assert batch.inference_logprobs[start:end] == case["sampling_logprobs"]
                seen[name] += 1
                start += length
    assert seen == Counter(originals.keys())


def test_resolved_settings_receipt_is_additive_and_records_unknown_values(tmp_path, monkeypatch):
    params = SimpleNamespace(**settings())
    evidence = resolved_sampling(params, "raw_logprobs", __file__)
    assert evidence["parameters"] == settings() and not evidence["unsupported_fields"]
    params.extra_args = object()
    assert resolved_sampling(params, "raw_logprobs", __file__)["unsupported_fields"] == ["extra_args"]
    monkeypatch.setenv(obs.ENV, str(tmp_path / "journals"))
    monkeypatch.setenv(obs.ID_ENV, "6be32bda-7b6c-4e40-bcf8-10dff8b1d4f8")

    class Engine:
        async def collective_rpc(self, method):
            return [{"rank": 0, "tensor_parallel_size": 1}]

    request = SimpleNamespace(stream=False, features=None, token_ids=[1, 2], cache_salt=None)
    plain = asyncio.run(obs.request_started(Engine(), request, "plain"))
    observed = asyncio.run(obs.request_started(Engine(), request, "observed", sampling_evidence=evidence))
    assert "sampling_evidence" not in plain and observed["sampling_evidence"] == evidence


@pytest.fixture
def checker():
    path = os.environ.get("PRIME_RL_CAPTURED_CHECKER_TEST_PATH")
    if not path:
        pytest.skip(
            "Set PRIME_RL_CAPTURED_CHECKER_TEST_PATH to the existing pinned Hub parity/check.py for boundary tests"
        )
    return load_checker({"comparator": path, "comparator_sha256": obs.file_identity(path)["sha256"]})


def test_settings_are_observed_or_explicitly_source_derived(tmp_path, checker):
    inputs, events = population(groups=1)
    cases = captured_groups(inputs, events)[0]["cases"]
    for case in cases:
        case["request"] = {"start": {"receipt": "f" * 64, "payload": {}}}
    with pytest.raises(ValueError, match="keep the existing captured tokens"):
        conventions({}, cases, checker)
    source = tmp_path / "source.py"
    source.write_text("# declared CPU source-derived fixture\n")
    derived = {
        "schema_version": 1,
        "provenance": "derived_from_pinned_source",
        "review_reference": "CPU test fixture",
        "native_source_sha256": "a" * 64,
        "sources": {str(source): obs.file_identity(source)},
        "logprobs_mode": "raw_logprobs",
        "parameters": settings(),
    }
    convention = tmp_path / "convention.json"
    convention.write_text(json.dumps(derived))
    result = conventions({"sampling_convention": str(convention)}, cases, checker)
    assert {item["evidence"]["provenance"] for item in result.values()} == {"derived_from_pinned_source"}
    retained_sampling = cases[0]["calls"][0]["sampling"]
    cases[0]["calls"][0]["sampling"] = None
    with pytest.raises(ValueError, match="Source-derived conventions require retained client"):
        conventions({"sampling_convention": str(convention)}, cases, checker)
    cases[0]["calls"][0]["sampling"] = retained_sampling
    evidence = resolved_sampling(SimpleNamespace(**settings()), "raw_logprobs", __file__)
    for case in cases:
        case["request"]["start"]["payload"]["sampling_evidence"] = evidence
    assert {item["evidence"]["provenance"] for item in conventions({}, cases, checker).values()} == {
        "observed_server_resolved"
    }
    cases[0]["calls"][0]["sampling"]["temperature"] = 0.7
    with pytest.raises(ValueError, match="temperature"):
        conventions({}, cases, checker)


@pytest.fixture
def legacy_sampling_case():
    from verifiers.v1.legacy import rollout_output_to_trace

    raw = rollout_output_to_trace(
        {
            "trajectory": [
                {
                    "prompt": [{"role": "user", "content": "CPU fixture"}],
                    "response": {"message": {"content": "fixture", "finish_reason": "stop"}},
                    "tokens": {"prompt_ids": [1, 2], "completion_ids": [3], "completion_logprobs": [-1.0]},
                }
            ]
        },
        task_idx=0,
    ).model_dump(mode="json")
    sample = trace_sample(raw)
    assert len(raw["calls"]) == 1 and raw["calls"][0]["sampling"] is None
    return {
        "case_id": raw["id"],
        "token_ids": sample.token_ids,
        "calls": raw["calls"],
        "request": {
            "start": {
                "receipt": "f" * 64,
                "payload": {
                    "sampling_evidence": resolved_sampling(SimpleNamespace(**settings()), "raw_logprobs", __file__)
                },
            }
        },
    }


def test_server_observation_supports_legacy_call_without_inventing_client_settings(legacy_sampling_case, checker):
    case = legacy_sampling_case
    original = copy.deepcopy(case)
    observed = conventions({}, [case], checker)[case["case_id"]]
    assert observed["client_sampling_observation"] == "absent"
    assert observed["evidence"] == case["request"]["start"]["payload"]["sampling_evidence"]
    assert case == original
    case["calls"][0]["sampling"] = {"temperature": 1.0, "max_tokens": 32768}
    cross_checked = conventions({}, [case], checker)[case["case_id"]]
    assert cross_checked["client_sampling_observation"] == "retained"
    assert all(observed[key] == cross_checked[key] for key in ("scoring", "generation", "evidence"))
    case["calls"][0]["sampling"]["max_tokens"] = 16384
    with pytest.raises(ValueError, match="Retained client setting differs"):
        conventions({}, [case], checker)


@pytest.mark.parametrize(
    "fault,match",
    [
        ("no_evidence", "not server-observed"),
        ("missing_parameter", "complete resolved sampling field roster"),
        ("unknown_parameter", "complete resolved sampling field roster"),
        ("unsupported", "unknown fields"),
        ("derived", "unknown fields"),
        ("schema", "unknown fields"),
        ("processed_logprobs", "raw full-vocabulary"),
        ("temperature", "temperature 1"),
        ("top_p", "warped"),
        ("min_tokens", "warped"),
        ("logit_bias", "custom processors"),
        ("no_calls", "exactly one"),
        ("multiple_calls", "exactly one"),
    ],
)
def test_absent_client_sampling_never_bypasses_resolved_controls(legacy_sampling_case, checker, fault, match):
    case = legacy_sampling_case
    payload = case["request"]["start"]["payload"]
    evidence = payload["sampling_evidence"]
    if fault == "no_evidence":
        payload.pop("sampling_evidence")
    elif fault == "missing_parameter":
        evidence["parameters"].pop("min_p")
    elif fault == "unknown_parameter":
        evidence["parameters"]["future_processor"] = None
    elif fault == "unsupported":
        evidence["unsupported_fields"] = ["extra_args"]
    elif fault == "derived":
        evidence["provenance"] = "derived_from_pinned_source"
    elif fault == "schema":
        evidence["schema_version"] = 2
    elif fault == "processed_logprobs":
        evidence["logprobs_mode"] = "processed_logprobs"
    elif fault == "temperature":
        evidence["parameters"]["temperature"] = 0.7
    elif fault == "top_p":
        evidence["parameters"]["top_p"] = 0.9
    elif fault == "min_tokens":
        evidence["parameters"]["min_tokens"] = 1
    elif fault == "logit_bias":
        evidence["parameters"]["logit_bias"] = {3: 0.5}
    elif fault == "no_calls":
        case["calls"] = []
    else:
        case["calls"] *= 2
    with pytest.raises(ValueError, match=match):
        conventions({}, [case], checker)


def native_scored_fixture(tmp_path, checker, monkeypatch):
    from prime_rl.utils.native_bf16 import emit_native

    identity = str(uuid.uuid4())
    journals = tmp_path / "trainer-journals"
    monkeypatch.setenv(obs.ENV, str(journals))
    monkeypatch.setenv(obs.ID_ENV, identity)
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")
    recipe = {
        "provider_sha256": "a" * 64,
        "interface_sha256": "b" * 64,
        "trainer_runtime_sha256": "c" * 64,
        "sampler_runtime_sha256": "d" * 64,
        "blas_preference": "cublas",
        "sampler_linear": "torch",
    }
    template_rows, _ = completion_rows(recipe, observation_id=identity)
    template = copy.deepcopy(
        next(row["payload"] for row in template_rows if row["event"] == "native_bf16_trainer_loaded")
    )
    manifest = {"directory": "/parent", "files": {"config.json": {"sha256": "a" * 64, "bytes": 1}}}
    state = template["state"]
    state["pid"] = os.getpid()
    state["load"].update(parent=manifest, pid=os.getpid())
    state["blas"].update(pid=os.getpid(), load=copy.deepcopy(state["load"]))
    emit_native("native_bf16_trainer_loaded", **template)
    sample = trace_sample(trace(completion=7))
    case = {
        "case_id": "case",
        "token_ids": sample.token_ids,
        "loss_mask": sample.mask,
        "sampling_logprobs": sample.logprobs,
        "sample": obs.sample_identity(sample.token_ids, sample.mask, sample.logprobs),
    }
    exporter = TokenExporter(tmp_path, rank=0)
    count = len(sample.token_ids)
    batch = {
        "input_ids": torch.tensor(sample.token_ids),
        "position_ids": torch.arange(count),
        "loss_mask": torch.tensor(sample.mask),
        "advantages": torch.ones(count),
        "inference_logprobs": torch.tensor(sample.logprobs),
        "env_names": ["case"] * count,
        "run_id": "run_default",
        "run_step": 1,
    }
    model_output = {"logprobs": torch.tensor(sample.logprobs), "entropy": torch.ones(count)}
    for event in ("forward_start", "forward_end"):
        emit_native("native_bf16_trainer_" + event, **{**template, "step": 1, "micro_step": 0})
    exporter.export(1, 0, batch, model_output, [count], SimpleNamespace())
    exporter.mark_stable({"run_default"})
    exporter.close()
    path = tmp_path / "run_default" / "token_exports" / "step_1" / "rank_0.jsonl"
    export = json.loads(path.read_text())
    for event in ("optimizer_start", "optimizer_complete", "closed"):
        emit_native("native_bf16_trainer_" + event, **{**template, "step": 1, "micro_step": None})
    rows = obs.read_journals(journals)
    assert [row["event"] for row in rows] == [
        "native_bf16_trainer_loaded",
        "native_bf16_trainer_forward_start",
        "native_bf16_trainer_forward_end",
        "trainer_tokens",
        "native_bf16_trainer_optimizer_start",
        "native_bf16_trainer_optimizer_complete",
        "native_bf16_trainer_closed",
    ]
    plan = {
        "observation_id": identity,
        "checkpoint": "sha256:" + checkpoint_identity(manifest),
        "runtime": {"trainer": {"effective_config": {"distributed_layout": {"processes": 1}}}},
    }
    semantics = {
        "case": {
            "scoring": {
                "normalization": "full_vocabulary",
                "temperatures": [1.0] * count,
                "resolved_processors": copy.deepcopy(checker.UNWARPED),
            },
            "generation": {
                "temperature": 1.0,
                "resolved_processors": copy.deepcopy(checker.UNWARPED),
                "request_receipt": "sha256:" + "f" * 64,
            },
        }
    }
    return rows, [export], [case], plan, {"native_bf16": recipe}, semantics


def test_native_token_export_binds_forward_and_rejects_transport_or_order_changes(tmp_path, monkeypatch, checker):
    monkeypatch.delenv(obs.ENV, raising=False)
    args = native_scored_fixture(tmp_path, checker, monkeypatch)
    records, acks = trainer_records(*args, checker)
    assert len(records) == len(acks) == 1 and records[0]["sampling_logprobs"][-1] == -1.0
    for mutation in ("token", "probability", "mask", "optimizer_order", "missing_case", "extra_rank"):
        changed = copy.deepcopy(args)
        if mutation == "token":
            changed[1][0]["token_ids"][-1] += 1
        elif mutation == "probability":
            changed[1][0]["inference_logprobs"][-1] = -2.0
        elif mutation == "mask":
            changed[1][0]["loss_mask"][-1] = False
        elif mutation == "optimizer_order":
            next(row for row in changed[0] if row["event"] == "native_bf16_trainer_optimizer_start")["sequence"] = 1
        elif mutation == "extra_rank":
            changed[1].append({**changed[1][0], "rank": 99})
        else:
            changed[1].clear()
        with pytest.raises(ValueError):
            trainer_records(*changed, checker)


def test_native_configuration_preserves_arithmetic_and_context(tmp_path):
    import tomli_w

    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.configs.trainer import TrainerConfig
    from prime_rl.utils.config import to_toml_dict

    recipe = {
        "provider_sha256": "a" * 64,
        "interface_sha256": "b" * 64,
        "trainer_runtime_sha256": "c" * 64,
        "sampler_runtime_sha256": "d" * 64,
        "blas_preference": "cublas",
        "sampler_linear": "torch",
    }
    authored = configs(recipe)
    authored["trainer"]["model"].update(seq_len=32768, cp=1, ep=1)
    authored["trainer"]["rollout_transport"] = {"type": "zmq"}
    authored["inference"]["vllm_extra"]["logprobs_mode"] = "raw_logprobs"
    request = {}
    for role, config_type in (("trainer", TrainerConfig), ("inference", InferenceConfig)):
        path = tmp_path / (role + ".toml")
        path.write_text(tomli_w.dumps(to_toml_dict(config_type.model_validate(authored[role]))))
        request[role] = str(path)
    before = TrainerConfig.model_validate(authored["trainer"]).model_dump(mode="json")
    root = tmp_path / "output"
    root.mkdir()
    trained, _, original = native_configs(request, root, [{"token_ids": [1] * 24000}] * 64, root / "parent")
    assert original == before
    assert trained["model"] == {**before["model"], "name": str(root / "parent")}
    assert trained["optim"] == {**before["optim"], "lr": 0.0}
    assert trained["max_concurrent_runs"] == trained["max_steps"] == 1
    assert original["rollout_transport"]["type"] == "zmq"
    assert trained["rollout_transport"] == {"type": "filesystem"}


def test_existing_numeric_checker_scores_raw_probabilities_and_keeps_tolerances(tmp_path, monkeypatch, checker):
    monkeypatch.delenv(obs.ENV, raising=False)
    args = native_scored_fixture(tmp_path, checker, monkeypatch)
    trained, acknowledgments = trainer_records(*args, checker)
    case = args[2][0]
    sampler = {
        key: copy.deepcopy(value)
        for key, value in trained[0].items()
        if key not in ("loss_mask", "sampling_logprobs", "sampling_logprob_cast")
    }
    sampler.update(
        engine_id="sampler-0", scored_mask=case["loss_mask"], logprobs=case["sampling_logprobs"], logprob_path="sample"
    )
    runtime = {
        "environment_manifest": "sha256:" + "a" * 64,
        "producer_revision": "b" * 40,
        "capture_code": "sha256:" + "c" * 64,
        "site": "CPU fixture",
        "container": "sha256:" + "d" * 64,
        "engine": "fixture",
        "effective_config": {
            "dtype": "torch.bfloat16",
            "quantization": None,
            "kv_cache_dtype": None,
            "attention_backend": "fixture",
            "tp_size": 1,
            "prefix_caching": False,
            "chunked_prefill": False,
            "cuda_graphs": False,
            "compile": False,
            "logprob_kernel": "fixture",
            "hardware": {"cpu": True},
            "distributed_layout": {"processes": 1},
        },
    }
    identity = {
        "checkpoint": args[3]["checkpoint"],
        "tokenizer": "sha256:" + "e" * 64,
        "chat_template": "sha256:" + "f" * 64,
        "inputs": checker.input_digest(trained),
        "policy_version": 0,
    }
    common = {
        "schema_version": 1,
        "kind": "prime_rl_parity_capture",
        "mode": "rollout",
        "simulation": True,
        "alignment": checker.ALIGNMENT,
        "identity": identity,
    }
    left = {
        **common,
        "role": "trainer",
        "runtime": {**runtime, "engine_ids": ["trainer-0"]},
        "load_acknowledgments": acknowledgments,
        "records": trained,
    }
    right = {
        **common,
        "role": "sampler",
        "runtime": {**runtime, "engine_ids": ["sampler-0"]},
        "load_acknowledgments": [{**acknowledgments[0], "engine_id": "sampler-0", "cache_policy_version": 0}],
        "records": [sampler],
    }
    probes = {
        "schema_version": 1,
        "kind": "prime_rl_parity_probes",
        "cases": [{"case_id": "case", "loss_mask": case["loss_mask"], "comparison_mask": case["loss_mask"]}],
    }
    limits = {"mean_abs_delta": 1e-4, "p99_abs_delta": 1e-4, "max_abs_delta": 1e-4, "mean_sampled_action_k3_fp64": 1e-4}
    tolerance = {
        "schema_version": 1,
        "kind": "prime_rl_parity_tolerance",
        "scope": checker.scope_of(left, right, probes),
        "limits": limits,
        "min_cases": 1,
        "min_tokens_per_case": 7,
        "logprob_floor": -100,
        "rationale": "CPU integration fixture, not a proposed GPU policy",
    }
    untouched = copy.deepcopy(tolerance)
    result = checker.compare(left, right, probes, tolerance)
    assert result["status"] == "passed" and result["simulation"] is True
    assert result["metrics"]["tokens"] == 7 and result["metrics"]["mean_abs_delta"] > 0
    assert tolerance == untouched
    left["records"][0]["logprobs"][-1] -= 0.1
    failed = checker.compare(left, right, probes, tolerance)
    assert failed["status"] == "failed"
    assert {row["group"] for row in failed["failures"]} == {"all", "case", "trainer-0 / sampler-0"}


def stationary_fixture(tmp_path, monkeypatch, *, acknowledge=True):
    from prime_rl.inference.request_consistency import VllmReloadPort, bind_worker
    from prime_rl.utils.native_bf16 import emit_native, native_request_completed, native_request_started
    from prime_rl.utils.request_consistency import RequestConsistency
    from prime_rl.utils.run_prepared import source_inventory
    from tests.unit.inference.test_request_consistency_integration import checkpoint, worker

    inputs, events = population(groups=1)
    screen = tmp_path / "screen"
    screen.mkdir()
    journals = tmp_path / "journals"
    identity, owner = str(uuid.uuid4()), str(uuid.uuid4())
    monkeypatch.setenv(obs.ENV, str(journals))
    monkeypatch.setenv(obs.ID_ENV, identity)
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")
    parent = checkpoint(tmp_path, "parent", b"initial")
    value = worker(parent)
    recipe = {
        "provider_sha256": "a" * 64,
        "interface_sha256": "b" * 64,
        "trainer_runtime_sha256": "c" * 64,
        "sampler_runtime_sha256": "d" * 64,
        "blas_preference": "cublas",
        "sampler_linear": "torch",
    }
    template, _ = completion_rows(recipe, observation_id=identity)
    state = next(row["payload"]["state"] for row in template if row["event"] == "native_bf16_sampler_loaded")

    class Engine:
        output_processor = SimpleNamespace(request_states={})

        async def pause_generation(self, **kwargs):
            pass

        async def reset_prefix_cache(self, **kwargs):
            return True

        async def resume_generation(self):
            pass

        async def collective_rpc(self, method, args=()):
            if method == "request_consistency_bind":
                self.physical = bind_worker(value, *args)
                return [self.physical]
            if method == "native_bf16_initialize":
                load = {**self.physical, "pid": os.getpid(), "weight_receipt": obs.worker_state(value)["receipt"]}
                state["process"].update(pid=os.getpid(), load=load)
                state["process"]["blas"].update(pid=os.getpid(), load=load)
                emit_native("native_bf16_sampler_loaded", state=state)
                return [state]
            if method == "rl_observation_state":
                return [copy.deepcopy(obs.worker_state(value))]
            if method == "native_bf16_state":
                return [copy.deepcopy(state)]
            assert method == "native_bf16_close"
            receipt = emit_native(
                "native_bf16_sampler_closed", state=state, calls={"0": {"dense": 4, "varlen": 4, "tokens": 36}}
            )
            return [
                {"state": state, "receipt": receipt, "owner": owner, "generation": 0, "rank": 0, "pid": os.getpid()}
            ]

    async def run():
        engine = Engine()
        port = VllmReloadPort(engine, owner, native_bf16=recipe)
        await port.initialize()
        gate = RequestConsistency(port, 2, on_close=port.record_native_bf16_close, on_poison=port.record_poison)
        for index in range(4):
            sample = trace_sample(trace())
            async with gate.request() as lease:
                ordinary = await obs.request_started(
                    engine,
                    SimpleNamespace(stream=False, features=None, token_ids=sample.token_ids[:2], cache_salt="0"),
                    str(index),
                    consistency={
                        "weight_update_consistency": "request_drain",
                        "consistency_generation": 0,
                        "consistency_engine_id": owner,
                    },
                )
                native = await native_request_started(engine, ordinary, recipe)
                lease.mark_submitted()
                output = SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            token_ids=sample.token_ids[2:],
                            logprobs=[
                                {token: SimpleNamespace(logprob=lp)}
                                for token, lp in zip(sample.token_ids[2:], sample.logprobs[2:], strict=True)
                            ],
                        )
                    ]
                )
                lease.mark_terminal()
                await obs.request_completed(engine, ordinary, output)
                await native_request_completed(engine, native)
        close_id = str(uuid.uuid4())
        closed = await gate.close(close_id, 0)
        pid = os.getpid()
        if acknowledge:
            with monkeypatch.context() as other:
                other.setattr(obs.os, "getpid", lambda: pid + 1)
                obs.emit(
                    "request_consistency_close_acknowledged",
                    engine_id=owner,
                    close_id=close_id,
                    generation=0,
                    closure_receipt=closed["closure_receipt"],
                )
        return {**closed, "engine_id": owner}

    closure = asyncio.run(run())
    inputs.update(parent=obs.checkpoint_manifest(parent), source=source_inventory())
    (screen / "inputs.json").write_text(json.dumps(inputs))
    (screen / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
    (screen / "result.json").write_text(
        json.dumps(
            {
                "status": "rejected",
                "cleanup_completed": True,
                "events": obs.file_identity(screen / "events.jsonl"),
                "policy_closure": closure,
            }
        )
    )
    return screen, journals, inputs


@pytest.mark.parametrize("wrapped,fault", [(False, None), (True, None), (True, "disabled"), (True, "write_failure")])
def test_cohort_cleanup_writes_durable_ack_from_retained_response_for_actual_reader(
    tmp_path, monkeypatch, wrapped, fault
):
    screen, journals, _ = stationary_fixture(tmp_path, monkeypatch, acknowledge=False)
    original = {path: path.read_bytes() for path in journals.glob("*.jsonl")}
    result = json.loads((screen / "result.json").read_text())
    with pytest.raises(ValueError, match="exact native orchestrator acknowledgement"):
        load_capture(screen, journals)
    response = tmp_path / "closure-response.json"
    closure = result["policy_closure"]
    response.write_text(json.dumps({"engines": [closure]} if wrapped else closure))
    receipt = tmp_path / "cleanup-report.json"
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    if fault == "disabled":
        environment.pop(obs.ENV)
    elif fault == "write_failure":
        blocked = tmp_path / "not-a-journal-directory"
        blocked.write_text("CPU fixture")
        environment[obs.ENV] = str(blocked)
    child = subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--offline",
            "--python",
            sys.executable,
            "python",
            "-B",
            "-c",
            "import asyncio,json,sys\n"
            "from pathlib import Path\n"
            "from prime_rl.utils.cohort_yield import close_policy_with_acknowledgements\n"
            "class Pool:\n"
            "    async def close_policy_requests(self, timeout):\n"
            "        assert timeout == 2\n"
            "        return json.loads(Path(sys.argv[1]).read_text())\n"
            "report={}\n"
            "try:\n"
            "    asyncio.run(close_policy_with_acknowledgements(Pool(), 2, report))\n"
            "finally:\n"
            "    Path(sys.argv[2]).write_text(json.dumps(report))\n",
            str(response),
            str(receipt),
        ],
        env=environment,
        text=True,
        capture_output=True,
        timeout=60,
    )
    report = json.loads(receipt.read_text())
    assert report["policy_closure"] == json.loads(response.read_text())
    assert all(path.read_bytes() == data for path, data in original.items())
    if fault:
        assert child.returncode != 0
        assert report["policy_closure_acknowledgements"] == []
        with pytest.raises(ValueError, match="exact native orchestrator acknowledgement"):
            load_capture(screen, journals)
    else:
        assert child.returncode == 0, child.stderr
        rows = obs.read_journals(journals)
        ack = next(row for row in rows if row["event"] == "request_consistency_close_acknowledged")
        assert ack["pid"] != os.getpid()
        assert ack["payload"] == {
            key: closure[key] for key in ("engine_id", "close_id", "generation", "closure_receipt")
        }
        assert report["policy_closure_acknowledgements"] == [
            {"engine_id": closure["engine_id"], "receipt": ack["receipt"]}
        ]
        retained = load_capture(screen, journals)
        assert len(retained["groups"][0]["cases"]) == 4
        assert (
            retained["engines"][closure["engine_id"]]["terminal"]["terminal_acknowledgement_receipt"] == ack["receipt"]
        )


def test_closed_native_cohort_joins_exact_population_and_relocated_evidence(tmp_path, monkeypatch):
    import shutil

    screen, journals, inputs = stationary_fixture(tmp_path, monkeypatch)
    retained = load_capture(screen, journals)
    assert len(retained["groups"][0]["cases"]) == 4
    assert retained["ambiguous_request_attribution"] == [f"case-0-{index}" for index in range(4)]
    relocated = tmp_path / "relocated"
    shutil.copytree(screen, relocated)
    assert load_capture(relocated, journals)["groups"] == retained["groups"]
    rows = obs.read_journals(journals)
    for fault in ("missing_native_end", "wrong_checkpoint", "changed_native_controls", "missing_close"):
        broken = copy.deepcopy(rows)
        parent = checkpoint_identity(inputs["parent"])
        if fault == "missing_native_end":
            broken.remove(next(row for row in broken if row["event"] == "native_bf16_request_completed"))
        elif fault == "wrong_checkpoint":
            parent = "a" * 64
        elif fault == "changed_native_controls":
            next(row for row in broken if row["event"] == "native_bf16_sampler_closed")["payload"]["state"]["process"][
                "pid"
            ] += 1
        else:
            broken.remove(next(row for row in broken if row["event"] == "request_consistency_closed"))
        with pytest.raises(ValueError):
            stationary_requests(broken, parent)


def test_prepare_seals_an_actual_native_cpu_capture_without_starting_processes(tmp_path, monkeypatch, checker):
    import tomli_w

    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.configs.trainer import TrainerConfig
    from prime_rl.utils.config import to_toml_dict

    screen, journals, inputs = stationary_fixture(tmp_path, monkeypatch)
    native = next(
        row["payload"]["state"] for row in obs.read_journals(journals) if row["event"] == "native_bf16_sampler_loaded"
    )
    authored = configs(native["process"]["recipe"])
    authored["trainer"]["model"].update(seq_len=32768, cp=1, ep=1)
    authored["inference"]["vllm_extra"]["logprobs_mode"] = "raw_logprobs"
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer_config.json").write_text(json.dumps({"chat_template": "CPU fixture template"}))
    facts = {
        "environment_manifest": "sha256:" + "a" * 64,
        "producer_revision": inputs["source"]["git_commit"],
        "site": "declared CPU fixture",
        "container": "sha256:" + "c" * 64,
        "hardware": {"cpu": True},
    }
    request = {
        "schema_version": 1,
        "simulation": False,
        "screen": str(screen),
        "observations": str(journals),
        "checkpoint": inputs["parent"]["directory"],
        "tokenizer": str(tokenizer),
        "devices": [0],
        "timeout_seconds": 60,
        "runtime": {"trainer": facts, "sampler": facts},
        "comparator": checker.__file__,
        "comparator_sha256": obs.file_identity(checker.__file__)["sha256"],
    }
    for role, config_type in (("trainer", TrainerConfig), ("inference", InferenceConfig)):
        path = tmp_path / (role + ".toml")
        path.write_text(tomli_w.dumps(to_toml_dict(config_type.model_validate(authored[role]))))
        request[role] = str(path)
    tolerance = tmp_path / "tolerance.json"
    tolerance.write_text(
        json.dumps(
            {
                "limits": {
                    "mean_abs_delta": 1e-4,
                    "p99_abs_delta": 1e-4,
                    "max_abs_delta": 1e-4,
                    "mean_sampled_action_k3_fp64": 1e-4,
                },
                "min_cases": 4,
                "min_tokens_per_case": 7,
                "logprob_floor": -100,
                "rationale": "CPU fixture only",
            }
        )
    )
    request["tolerance"] = str(tolerance)
    source = Path(__file__).parents[2] / "src" / "prime_rl" / "inference" / "vllm" / "serving_tokens.py"
    convention = tmp_path / "source-convention.json"
    convention.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provenance": "derived_from_pinned_source",
                "review_reference": "CPU fixture only",
                "native_source_sha256": inputs["source"]["content_sha256"],
                "sources": {str(source): obs.file_identity(source)},
                "logprobs_mode": "raw_logprobs",
                "parameters": settings(),
            }
        )
    )
    request["sampling_convention"] = str(convention)
    output = tmp_path / "scoring"
    plan = prepare(request, output)
    unchanged(plan)
    assert plan["case_ids"] == [f"case-0-{index}" for index in range(4)]
    assert not (output / "processes.json").exists()
    assert (output / "parent" / "model.safetensors").read_bytes() == (
        tmp_path / "parent" / "model.safetensors"
    ).read_bytes()
    (output / "trainer.toml").write_text("changed")
    with pytest.raises(ValueError, match="input changed"):
        unchanged(plan)
