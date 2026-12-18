"""CPU simulation crosses the same scheduler, request, receipt and collector boundaries."""

import asyncio
import copy
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from prime_rl.utils import matched_attention_driver as driver
from prime_rl.utils import parity_capture as capture


@pytest.fixture(scope="session")
def original_source(tmp_path_factory):
    root = tmp_path_factory.mktemp("original-native-source")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for path in driver.MATH_SOURCES:
        target = root / "src/prime_rl" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# synthetic immutable native source\n")
    subprocess.run(["git", "add", "src"], cwd=root, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=CPU Test",
            "-c",
            "user.email=cpu@example.invalid",
            "commit",
            "-qm",
            "synthetic baseline",
        ],
        cwd=root,
        check=True,
    )
    return root, subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


@pytest.fixture
def prepared(tmp_path, original_source):
    original = tmp_path / "original"
    original.mkdir()
    probes = [
        {
            "case_id": name,
            "prompt_token_ids": [driver.ASSIGNMENTS[name] + 1, 2, 3],
            "loss_mask": [False, True, True],
            "comparison_mask": [False, True, True],
        }
        for name in driver.ASSIGNMENTS
    ]
    source = {
        "schema_version": 1,
        "kind": "prime_rl_parity_plan",
        "simulation": True,
        "trainer_ranks": [0, 1, 2, 3],
        "sampler_worker_ranks": [0],
        "checkpoints": {"A": {"files": {"weights": "sha256:fixture"}, "directory": "/fixture/A"}},
        "runtime": {
            "trainer": {
                "effective_config": {
                    "native_model_config": {
                        "optimization_dtype": "float32",
                        "reduce_dtype": "float32",
                        "attn": "flash_attention_2",
                        "impl": "hf",
                        "cp": 1,
                        "ep": 1,
                    },
                    "distributed_layout": {"processes": 4, "nodes": 1},
                }
            },
            "sampler": {
                "effective_config": {
                    "tp_size": 1,
                    "attention_backend": "TRITON_ATTN",
                    "chunked_prefill": False,
                    "cuda_graphs": False,
                    "compile": False,
                }
            },
        },
        "phases": {
            "fixed": {"checkpoint": "A", "policy_version": 0, "mode": "fixed_score", "probes": probes},
            "reloaded": {},
            "rollout": {},
        },
    }
    for role in ("trainer", "sampler"):
        source["runtime"][role]["producer_revision"] = original_source[1]
    source["phases"]["fixed"]["tolerance"] = {
        "limits": {"mean_abs_delta": 0.02, "max_abs_delta": 0.2, "p99_abs_delta": 0.1, "mean_pointwise_k3_fp64": 0.002},
        "min_tokens_per_case": 2,
        "logprob_floor": -100,
    }
    driver.write_json(original / "plan.json", source)
    driver.write_json(original / "request.json", {"seed": 42})
    journal = capture.Journal(source, "fixed", "sampler", "sampler-0", root=original / "journals")
    checkpoint = capture.digest(source["checkpoints"]["A"]["files"])
    journal.begin("load", {"checkpoint": checkpoint})
    journal.loaded(checkpoint, {"simulation": True})
    for probe in source["phases"]["fixed"]["probes"]:
        journal.start_forward(
            {
                "case_id": probe["case_id"],
                "token_ids": probe["prompt_token_ids"],
                "sampling_params": capture.sampling_snapshot(sampling_params()),
            }
        )
        journal.end_forward()
    journal.file.close()
    config = tmp_path / "source.toml"
    config.write_text("# synthetic fixture\n")
    request = {
        "schema_version": 1,
        "kind": "prime_rl_matched_attention_request",
        "session": "cpu-trial",
        "original_capture": str(original),
        "original_plan_sha256": capture.file_digest(original / "plan.json"),
        "original_source": str(original_source[0]),
        "original_source_revision": original_source[1],
        "trainer_config": str(config),
        "sampler_config": str(config),
        "devices": {"trainer": [0, 1, 2, 3], "sampler": [4]},
        "timeout_seconds": 5,
        "seed": 42,
    }
    root = tmp_path / "output"
    plan = driver.prepare(request, root)
    return root, plan, request


def sampling_params():
    return SimpleNamespace(
        temperature=1.0,
        top_k=-1,
        top_p=1.0,
        min_p=0.0,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        min_tokens=0,
        logit_bias=None,
        allowed_token_ids=None,
        bad_words=None,
        structured_outputs=None,
        extra_args=None,
        thinking_token_budget=None,
        repetition_detection=None,
        n=1,
        logprobs=1,
        prompt_logprobs=1,
        max_tokens=1,
        seed=42,
        stop=None,
        stop_token_ids=None,
        ignore_eos=False,
        logprob_token_ids=None,
    )


def tensors(arm="native"):
    value = 1.5 if arm == "matched" else 1.0
    return {
        "input_ids": torch.tensor([1, 2, 3]),
        "positions": torch.arange(3),
        "score_positions": torch.tensor([1, 2]),
        "logprobs": torch.tensor([-value, -value], dtype=torch.float64),
        "norm_output": torch.full((3, 2), value),
        "layer1_input": torch.full((3, 2), value),
        "layer0_output": torch.full((3, 2), value),
    }


def save_synthetic(plan, root, row, context, scores, end, settings, journal):
    # Explicit simulated adapter: no native kernel or worker file claims.
    assert plan["simulation"] is True
    metadata = {
        **row,
        "session": plan["session"],
        "engine": "sampler" if context.get("loaded_generation") else "trainer",
        "checkpoint": context["checkpoint"],
        "policy_version": 0,
        "simulation": True,
        "completed": True,
        "cache_reset": context.get("cache_reset"),
        "settings": settings,
        "forward_context": context,
        "journal": str(journal),
        "attention_records": {"0": "synthetic-not-observation"},
        "raw_prompt_scores": scores or [None, -1.0, -1.0],
    }
    values = tensors(row["arm"])
    values["input_ids"] = torch.tensor(driver.probe_for(plan, row["case_id"])["prompt_token_ids"])
    return driver.save_forward(Path(root) / "forwards" / row["repeat_id"], metadata, values)


def trainer_fixtures(root, plan):
    for rank in plan["trainer_ranks"]:
        journal = capture.Journal(plan, "fixed", "trainer", f"trainer-{rank}", root=root / "journals")
        checkpoint = capture.digest(plan["checkpoints"]["A"]["files"])
        journal.begin("load", {"checkpoint": checkpoint})
        journal.loaded(checkpoint, {"native_load_completed": False, "simulation": True})
        for row in [r for r in driver.schedule(plan, "trainer") if r["rank"] == rank]:
            journal.start_forward({**row, "sequence_lengths": [3]})
            context = capture.forward_observation_context(journal, **row, cache_reset=None)
            journal.emit("scored", {"scores": [None, -1, -1]})
            journal.end_forward()
            save_synthetic(plan, root, row, context, [], {}, {"use_cache": False}, journal.path)
            journal.emit("resharded", {"repeat_id": row["repeat_id"]})
        journal.file.close()


class SimulatedEngine:
    def __init__(self, plan, fault=None):
        self.plan, self.fault = plan, fault
        self.actions = []
        self.context = None

    async def reset_prefix_cache(self, **kwargs):
        assert kwargs == {"reset_running_requests": False, "reset_connector": True}
        self.actions.append("reset")
        return False if self.fault == "reset" else True

    async def collective_rpc(self, method, args=()):
        self.actions.append(method)
        if method == "diagnostic_load":
            self.loaded = {
                "rank": 0,
                "plan": capture.digest(self.plan),
                "phase": "fixed",
                "checkpoint": capture.digest(self.plan["checkpoints"]["A"]["files"]),
                "policy_version": 0,
                "generation": 1,
                "load_nonce": args[2],
            }
            return [self.loaded]
        if method == "diagnostic_close":
            return [{"rank": 0, "generation": 1, "closed": self.fault != "close"}]
        if method == "diagnostic_begin":
            self.context = args[0]
            assert args[1] == self.context["arm"]
            assert (args[2] is None) == (args[1] == "native")
        elif method == "diagnostic_end":
            assert args == (self.context["request_id"],)
        ack = {
            **self.loaded,
            **{k: self.context[k] for k in ("request_id", "repeat_id", "forward_start_receipt", "cache_reset")},
            "context": copy.deepcopy(self.context),
            "wrapper_restored": True,
            "load_state_sha256": capture.digest(self.loaded),
        }
        if self.fault == "generation":
            ack["generation"] += 1
        if self.fault == "bind-id" and method == "diagnostic_begin":
            ack["request_id"] = "stale"
        if self.fault == "end-id" and method == "diagnostic_end":
            ack["repeat_id"] = "stale"
        if self.fault == "restore" and method == "diagnostic_end":
            ack["wrapper_restored"] = False
        return [ack]

    async def generate(self, prompt, params, request_id):
        self.actions.append("generate")
        assert prompt == {"prompt_token_ids": driver.probe_for(self.plan, self.context["case_id"])["prompt_token_ids"]}
        if self.fault == "exception":
            raise RuntimeError("simulated native failure")
        value = -1.5 if self.context["arm"] == "matched" else -1.0
        scores = [None, {2: SimpleNamespace(logprob=value)}, {3: SimpleNamespace(logprob=value)}]
        if self.fault == "missing-score":
            scores[1] = None
        yield SimpleNamespace(
            request_id="stale" if self.fault == "output-id" else request_id,
            prompt_token_ids=prompt["prompt_token_ids"],
            finished=self.fault != "unfinished",
            outputs=[SimpleNamespace(token_ids=[4])],
            prompt_logprobs=scores,
        )


def run_fixture(root, plan, fault=None):
    trainer_fixtures(root, plan)
    engine = SimulatedEngine(plan, fault)
    rows = asyncio.run(driver.sample_schedule(engine, plan, root, sampling_params(), assemble=save_synthetic))
    driver.write_json(root / "sampler-shutdown.json", {"engine_context_exited": True, "simulation": True})
    return engine, rows


def test_complete_cpu_decision_path(prepared):
    root, plan, _ = prepared
    engine, rows = run_fixture(root, plan)
    assert len(rows) == 28
    assert engine.actions == ["diagnostic_load"] + [
        x for _ in range(28) for x in ("reset", "diagnostic_begin", "generate", "diagnostic_end")
    ] + ["diagnostic_close"]
    result = driver.collect(root, context_control=lambda *args: {"interpretation_qualified": False, "simulation": True})
    assert result["status"] == "controls_stable"
    assert result["simulation"] is True and result["runtime_qualified"] is False
    assert result["original_pipeline_interpretation_qualified"] is False
    assert result["cases"]["english"]["sampler_controls"]["intervention_effect"]["byte_exact"] is False


@pytest.mark.parametrize(
    "fault",
    [
        "reset",
        "generation",
        "bind-id",
        "end-id",
        "restore",
        "output-id",
        "missing-score",
        "unfinished",
        "exception",
        "close",
    ],
)
def test_bad_or_stale_worker_evidence_fails_and_closes(prepared, fault):
    root, plan, _ = prepared
    trainer_fixtures(root, plan)
    engine = SimulatedEngine(plan, fault)
    with pytest.raises((ValueError, RuntimeError)):
        asyncio.run(driver.sample_schedule(engine, plan, root, sampling_params(), assemble=save_synthetic))
    assert engine.actions[-1] == "diagnostic_close"
    events = [json.loads(line) for line in (root / "journals/fixed.sampler.sampler-0.jsonl").read_text().splitlines()]
    assert any(e["event"] == "failed" for e in events)
    assert not (root / "sampler-records.json").exists()


@pytest.mark.parametrize(
    "mutation", ["duplicates", "reorder", "shift", "extra", "missing", "changed-load", "changed-reset"]
)
def test_collector_rejects_corrupt_full_campaign(prepared, mutation):
    root, plan, _ = prepared
    run_fixture(root, plan)
    record_path = root / "forwards/cpu-trial.english.A1/record.json"
    if mutation in ("duplicates", "extra", "missing", "changed-load", "changed-reset"):
        record = driver.read(record_path)
        if mutation == "duplicates":
            record["repeat_id"] = "cpu-trial.english.N1"
        if mutation == "changed-load":
            record["checkpoint"] = "sha256:changed"
        if mutation == "changed-reset":
            record["cache_reset"]["repeat_id"] = "stale"
        if mutation == "missing":
            record_path.unlink()
        else:
            driver.write_json(record_path, record)
        if mutation == "extra":
            extra = root / "forwards/unexpected"
            extra.mkdir()
            (extra / "record.json").write_bytes(record_path.read_bytes())
    elif mutation == "shift":
        from safetensors.torch import save

        record = driver.load_forward(record_path)
        record["tensors"]["score_positions"] += 1
        raw = save(record.pop("tensors"))
        (record_path.parent / "tensors.safetensors").write_bytes(raw)
        record["tensor_sha256"] = capture.file_digest(record_path.parent / "tensors.safetensors").removeprefix(
            "sha256:"
        )
        original = driver.read(record_path)
        original["tensor_sha256"] = record["tensor_sha256"]
        driver.write_json(record_path, original)
    else:
        path = root / "journals/fixed.sampler.sampler-0.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines()]
        starts = [e for e in events if e["event"] == "forward_start"]
        starts[0]["payload"]["repeat_id"] = "cpu-trial.english.N2"
        # Rehash to prove chronology validation, rather than only a chain checksum, rejects it.
        previous = None
        for e in events:
            e["previous"] = previous
            e["receipt"] = capture.digest({k: v for k, v in e.items() if k != "receipt"})
            previous = e["receipt"]
        path.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises((ValueError, FileNotFoundError)):
        driver.collect(root, context_control=lambda *args: {"interpretation_qualified": False})


@pytest.mark.parametrize(
    "field,value",
    [
        ("kind", "prime_rl_parity_plan"),
        ("trainer_ranks", [0]),
        ("sampler_worker_ranks", [0, 1]),
        ("session", "../escape"),
    ],
)
def test_fixed_contract_refuses_drift(prepared, field, value):
    _, plan, _ = prepared
    plan[field] = value
    with pytest.raises(ValueError):
        driver.validate_plan(plan)


def test_fixed_plan_never_enables_old_three_phase_capture(prepared, monkeypatch):
    root, _, _ = prepared
    monkeypatch.setenv("PRIME_RL_PARITY_PLAN", str(root / "plan.json"))
    monkeypatch.setenv("PRIME_RL_PARITY_PHASE", "fixed")
    with pytest.raises(ValueError):
        capture.settings()


def test_original_plan_and_precision_remain_unchanged(prepared):
    root, plan, request = prepared
    assert capture.file_digest(Path(request["original_capture"]) / "plan.json") == request["original_plan_sha256"]
    assert driver.verify_prepared(root) == plan
    plan["runtime"]["trainer"]["effective_config"]["native_model_config"]["reduce_dtype"] = "bfloat16"
    with pytest.raises(ValueError, match="precision"):
        driver.validate_plan(plan)


def test_real_subprocess_boundary_success(prepared):
    root, plan, request = prepared
    commands = {role: [sys.executable, "-c", "print('explicit simulated child')"] for role in ("trainer", "sampler")}
    result = driver.run(request, root, plan, commands=commands)
    assert result["status"] == "captured" and result["simulation"] is True
    assert all(p["returncode"] == 0 for p in result["processes"])


@pytest.mark.parametrize("mode", ["fail", "timeout"])
def test_failed_children_preserve_evidence_and_unowned_process(prepared, mode):
    root, plan, request = prepared
    request["timeout_seconds"] = 0.2 if mode == "timeout" else 5
    commands = {
        role: [sys.executable, "-c", "import time; time.sleep(60)" if mode == "timeout" else "raise SystemExit(7)"]
        for role in ("trainer", "sampler")
    }
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        with pytest.raises((ValueError, TimeoutError, subprocess.TimeoutExpired)):
            driver.run(request, root, plan, commands=commands)
        os.kill(unrelated.pid, 0)
        result = driver.read(root / "processes.json")
        assert result["status"] == "failed" and len(result["processes"]) == 1
        assert result["processes"][0]["returncode"] is not None
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=5)


def test_simulation_cannot_be_hidden(prepared):
    root, plan, request = prepared
    plan["simulation"] = False
    with pytest.raises(ValueError, match="simulation only"):
        driver.run(request, root, plan, commands={})


def test_inherited_parity_activation_refused(prepared, monkeypatch):
    root, plan, request = prepared
    monkeypatch.setenv("PRIME_RL_PARITY_PLAN", "stale.json")
    with pytest.raises(ValueError, match="ordinary parity"):
        driver.run(request, root, plan, commands={})


def test_sigterm_collects_only_owned_children(prepared):
    root, plan, request = prepared
    script = """import json,sys\nfrom pathlib import Path\nfrom prime_rl.utils import matched_attention_driver as d\nr=Path(sys.argv[1]); p=d.read(r/'plan.json'); q=d.read(r/'request.json')\ncommands={k:[sys.executable,'-c',\"import time; print('ready',flush=True); time.sleep(60)\"] for k in ('trainer','sampler')}\nd.run(q,r,p,commands=commands)\n"""
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(root)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        until = time.monotonic() + 5
        while not (root / "trainer.log").exists() or not (root / "trainer.log").read_text():
            assert time.monotonic() < until
            time.sleep(0.02)
        child.send_signal(signal.SIGTERM)
        assert child.wait(timeout=5) == 143
        receipt = driver.read(root / "processes.json")
        assert receipt["status"] == "failed" and receipt["error_type"] == "SystemExit"
        assert all(r["returncode"] is not None for r in receipt["processes"])
    finally:
        if child.poll() is None:
            child.kill()
        child.wait()


def tensor_record(path, facts, values):
    from safetensors.torch import save

    path.parent.mkdir(parents=True, exist_ok=True)
    raw = save({k: v.contiguous() for k, v in values.items()})
    path.with_suffix(".safetensors").write_bytes(raw)
    driver.write_json(
        path,
        {
            **facts,
            "tensor_file": path.with_suffix(".safetensors").name,
            "tensor_sha256": capture.file_digest(path.with_suffix(".safetensors")).removeprefix("sha256:"),
            "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in values.items()},
        },
    )


def captured_trainer_case(plan, root, *, ordinary=False):
    row = driver.schedule(plan, "trainer")[0]
    journal = capture.Journal(plan, "fixed", "trainer", "trainer-0", root=root / "journals")
    checkpoint = capture.digest(plan["checkpoints"]["A"]["files"])
    journal.begin("load", {"checkpoint": checkpoint})
    journal.loaded(checkpoint, {"simulation": True})
    journal.start_forward({**row, "sequence_lengths": [3]})
    context = capture.forward_observation_context(journal, **row, cache_reset=None)
    identity = {k: context[k] for k in ("plan", "phase", "checkpoint", "policy_version")}
    folder = root / "journals/hidden/fixed/trainer-0"
    hidden_values = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "positions": torch.tensor([[0, 1, 2]]),
        "norm_output": torch.ones(1, 3, 2),
        "decoder1_input": torch.ones(1, 3, 2),
    }
    execution = {
        "model_training": True,
        "grad_enabled": True,
        "inference_mode": False,
        "hf_gradient_checkpointing": False,
        "checkpoint_wrappers": [],
        "decoder_layers_observed": [0, 1],
    }
    gradients = {key: key not in ("input_ids", "positions") for key in hidden_values}
    hidden = folder / "forward-000001.json"
    tensor_record(
        hidden,
        {
            "forward_completed": True,
            "capture_error": None,
            "identity": identity,
            "forward_context": context,
            "execution_context": execution,
            "requires_grad": gradients,
        },
        hidden_values,
    )
    observation_paths = []
    for layer in (0, 1):
        values = {
            "input_ids": hidden_values["input_ids"],
            "positions": hidden_values["positions"],
            "query": torch.ones(1, 2, 3, 2),
            "key": torch.ones(1, 1, 3, 2),
            "value": torch.ones(1, 1, 3, 2),
            "projection_input": torch.ones(1, 3, 2),
            "output": torch.ones(1, 3, 2, 2),
        }
        path = folder / "attention" / f"attention-00000{layer + 1}-layer-{layer}.json"
        tensor_record(
            path,
            {
                "schema_version": 1,
                "kind": "prime_rl_attention_operand_observation",
                "attention_returned": True,
                "sampler": False,
                "layer": layer,
                "identity": identity,
                "forward_context": context,
                "hidden_forward_record": hidden.name,
                "runtime": {"synthetic": True},
                "native_attention": {"source": "synthetic"},
                "fa_dispatch": {"mode": "synthetic"},
                "execution_context": execution,
            },
            values,
        )
        observation_paths.append(str(path))
    boundary = folder / "decoder1.json"
    tensor_record(
        boundary,
        {"boundary": "decoder_layer1_input", "forward_context": context},
        {"layer1_input": hidden_values["decoder1_input"]},
    )
    scores = [None, -1.0, -1.0]
    journal.emit("scored", {**row, "scores": scores})
    journal.end_forward()
    journal.file.close()
    if ordinary:
        exports = root / "fixed/run_default/token_exports/step_1/rank_0.jsonl"
        exports.parent.mkdir(parents=True)
        exports.write_text(
            json.dumps({"token_ids": [1, 2, 3], "position_ids": [0, 1, 2], "trainer_logprobs": scores}) + "\n"
        )
    end = {
        "hidden_record": str(hidden),
        "layer1_record": str(boundary),
        "attention_records": observation_paths,
        "wrapper_restored": True,
    }
    return row, context, scores, end, journal.path


def test_real_tensor_assembly_joins_completed_boundary_and_scores(prepared):
    root, plan, _ = prepared
    args = captured_trainer_case(plan, root)
    row, context, scores, end, journal = args
    path = driver.assemble_forward(plan, root, row, context, scores, end, {"use_cache": False}, journal)
    record = driver.load_forward(path)
    assert record["tensors"]["layer1_input"].shape == (3, 2)
    assert record["tensors"]["logprobs"].tolist() == [-1.0, -1.0]
    assert record["attention_records"].keys() == {"0", "1"}
    assert driver.validate_forward_receipts(plan, root, row, record)


@pytest.mark.parametrize(
    "fault", ["boundary-context", "decoder-input", "missing-score", "hidden-incomplete", "attention-context"]
)
def test_tensor_assembly_refuses_misjoined_or_incomplete_native_evidence(prepared, fault):
    root, plan, _ = prepared
    row, context, scores, end, journal = captured_trainer_case(plan, root)
    if fault == "missing-score":
        scores[1] = None
    elif fault == "decoder-input":
        tensor_record(
            Path(end["layer1_record"]),
            {"boundary": "decoder_layer1_input", "forward_context": context},
            {"layer1_input": torch.zeros(1, 3, 2)},
        )
    else:
        selected = (
            end["layer1_record"]
            if fault == "boundary-context"
            else end["hidden_record"]
            if fault == "hidden-incomplete"
            else end["attention_records"][0]
        )
        record = driver.read(selected)
        if fault == "hidden-incomplete":
            record["forward_completed"] = False
        else:
            record["forward_context"]["request_id"] = "stale"
        driver.write_json(selected, record)
    with pytest.raises(ValueError):
        driver.assemble_forward(plan, root, row, context, scores, end, {"use_cache": False}, journal)


@pytest.mark.parametrize("fault", [None, "legacy", "context", "score", "source"])
def test_original_context_requires_observed_facts_and_unchanged_scores(prepared, fault):
    root, plan, _ = prepared
    plan["original_math_sources"] = driver.math_source_pins()
    driver.write_json(root / "plan.json", plan)
    row, context, scores, end, journal = captured_trainer_case(plan, root)
    fresh = driver.load_forward(
        driver.assemble_forward(plan, root, row, context, scores, end, {"use_cache": False}, journal)
    )
    original = Path(plan["original_capture"])
    old_plan = driver.read(original / "plan.json")
    old_plan["session"] = plan["session"]
    # Session is diagnostic metadata; original scientific fields are unchanged.
    driver.write_json(original / "plan.json", old_plan)
    _, _, _, old_end, _ = captured_trainer_case(old_plan, original, ordinary=True)
    if fault in ("legacy", "context"):
        p = Path(old_end["hidden_record"])
        h = driver.read(p)
        if fault == "legacy":
            h.pop("execution_context")
        else:
            h["execution_context"]["model_training"] = False
        driver.write_json(p, h)
    if fault == "score":
        fresh["tensors"]["logprobs"][0] -= 0.01
    if fault == "source":
        plan["original_math_sources"] = {}
    result = driver.original_context_control(plan, root, fresh)
    assert result["interpretation_qualified"] is (fault is None)
    if fault == "legacy":
        assert result["missing_context"]


def test_score_metrics_preserve_fp64_small_differences():
    a = torch.tensor([-8.0, -9.0], dtype=torch.float64)
    result = driver.difference_metrics(a, a + 1e-10)
    assert result["different_elements"] == 2 and 0 < result["mean_abs"] < 1e-9


def test_trainer_instability_blocks_sampler_before_load(prepared):
    root, plan, _ = prepared
    trainer_fixtures(root, plan)
    p = root / "forwards/cpu-trial.english.T2/record.json"
    record = driver.load_forward(p)
    record["tensors"]["norm_output"] += 1
    tensor_record(
        p, {k: v for k, v in record.items() if k not in ("tensor_file", "tensor_sha256", "tensors")}, record["tensors"]
    )
    engine = SimulatedEngine(plan)
    with pytest.raises(ValueError, match="trainer repetitions"):
        asyncio.run(driver.sample_schedule(engine, plan, root, sampling_params(), assemble=save_synthetic))
    assert engine.actions == []


@pytest.mark.parametrize("enabled", [True, False])
def test_chunked_prefill_feature_is_preserved_but_not_treated_as_observed_chunk(prepared, enabled):
    _, plan, _ = prepared
    plan["runtime"]["sampler"]["effective_config"]["chunked_prefill"] = enabled
    assert driver.validate_plan(plan)["runtime"]["sampler"]["effective_config"]["chunked_prefill"] is enabled


def test_per_case_original_score_limits_stay_separate_from_control_stability(prepared):
    root, plan, _ = prepared
    run_fixture(root, plan)
    result = driver.collect(root, context_control=lambda *args: {"interpretation_qualified": False})
    checks = result["cases"]["english"]["fixed_score_checks"]
    assert checks["N1"]["passed"] is True
    assert checks["B1"]["passed"] is False
    assert {x["metric"] for x in checks["B1"]["failures"]} == {
        "mean_abs_delta",
        "p99_abs_delta",
        "max_abs_delta",
        "mean_pointwise_k3_fp64",
    }
    assert result["status"] == "controls_stable" and result["ordinary_rl_qualified"] is False
    assert result["original_fixed_tolerance"] == plan["phases"]["fixed"]["tolerance"]


def test_evidence_write_failure_closes_engine_and_keeps_failed_journal(prepared, monkeypatch):
    root, plan, _ = prepared
    trainer_fixtures(root, plan)
    engine = SimulatedEngine(plan)
    original = driver.write_json

    def fail(path, value):
        if Path(path).name == "record.json":
            raise OSError("simulated evidence volume failure")
        original(path, value)

    monkeypatch.setattr(driver, "write_json", fail)
    with pytest.raises(OSError, match="evidence volume"):
        asyncio.run(driver.sample_schedule(engine, plan, root, sampling_params(), assemble=save_synthetic))
    events = [json.loads(line) for line in (root / "journals/fixed.sampler.sampler-0.jsonl").read_text().splitlines()]
    assert any(e["event"] == "failed" for e in events)
    assert engine.actions[-1] == "diagnostic_close"


def test_complete_forward_cannot_change_score_population_even_consistently(prepared):
    root, plan, _ = prepared
    run_fixture(root, plan)
    for path in (root / "forwards").glob("*/record.json"):
        record = driver.load_forward(path)
        values = record.pop("tensors")
        values["input_ids"][0] = 42
        tensor_record(path, record, values)
    with pytest.raises(ValueError, match="token population"):
        driver.collect(root, context_control=lambda *args: {"interpretation_qualified": False})


def test_physical_cache_changes_and_unused_tail_do_not_change_consumed_values():
    def cache(block, tail):
        physical = torch.full((2, 1, 4, 4), tail)
        physical[block, 0, :3] = torch.arange(12).reshape(3, 4).float()
        from prime_rl.utils.attention_observer import compact_blocks

        table = torch.tensor([[block]], dtype=torch.int32)
        lengths = torch.tensor([3], dtype=torch.int32)
        compact, logical, _ = compact_blocks(physical, table, lengths)
        return {
            "kv_cache": compact,
            "block_table": table,
            "compact_block_table": logical,
            "slot_mapping": torch.arange(3) + block * 4,
            "seq_lens": lengths,
            "query_start_loc": torch.tensor([0, 3]),
        }

    left = cache(0, float("nan"))
    right = cache(1, -999.0)
    a = driver.comparison_operands(left, sampler=True)
    b = driver.comparison_operands(right, sampler=True)
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert all(torch.isfinite(value).all() for value in a.values())
    assert torch.isnan(left["kv_cache"]).any()  # raw evidence is unchanged
    right["kv_cache"][0, 0, 0, 0] += 1
    c = driver.comparison_operands(right, sampler=True)
    assert not torch.equal(a["cached_key"], c["cached_key"])


@pytest.mark.parametrize("revision", ["HEAD", "1234567", "0" * 40])
def test_original_source_requires_exact_declared_revision(prepared, revision):
    _, plan, request = prepared
    with pytest.raises(ValueError):
        driver.retained_math_source_pins(request["original_source"], revision, plan["runtime"])


def test_original_source_path_must_contain_declared_git_object(prepared, tmp_path):
    _, plan, request = prepared
    empty = tmp_path / "no-source"
    empty.mkdir()
    with pytest.raises(subprocess.CalledProcessError):
        driver.retained_math_source_pins(empty, request["original_source_revision"], plan["runtime"])


def test_original_source_ignores_dirty_files_and_binds_both_roles(prepared):
    _, plan, request = prepared
    source = Path(request["original_source"])
    revision = request["original_source_revision"]
    before = driver.retained_math_source_pins(source, revision, plan["runtime"])
    target = source / "src/prime_rl" / driver.MATH_SOURCES[0]
    old = target.read_bytes()
    try:
        target.write_text("uncommitted file change\n")
        assert driver.retained_math_source_pins(source, revision, plan["runtime"]) == before
    finally:
        target.write_bytes(old)
    plan["runtime"]["sampler"]["producer_revision"] = "f" * 40
    with pytest.raises(ValueError, match="producer runtime"):
        driver.retained_math_source_pins(source, revision, plan["runtime"])


def test_prepared_config_mutation_fails_before_launch(prepared):
    root, _, _ = prepared
    (root / "trainer.toml").write_text("changed = true\n")
    with pytest.raises(ValueError, match="Prepared config changed"):
        driver.verify_prepared(root)


@pytest.mark.parametrize(
    "field,value", [("seed", 7), ("timeout_seconds", 1234), ("devices", {"trainer": [0], "sampler": [0]})]
)
def test_prepared_request_mutations_are_rejected(prepared, field, value):
    root, _, request = prepared
    request[field] = value
    driver.write_json(root / "request.json", request)
    with pytest.raises(ValueError, match="Prepared request changed"):
        driver.verify_prepared(root)


def test_prepare_rejects_changed_fixed_sampling_seed(prepared, tmp_path):
    _, _, request = prepared
    request["seed"] = 7
    with pytest.raises(ValueError, match="sampling"):
        driver.prepare(request, tmp_path / "other")


def test_changed_resolved_sampling_params_block_before_native_load(prepared):
    root, plan, _ = prepared
    trainer_fixtures(root, plan)
    engine = SimulatedEngine(plan)
    params = sampling_params()
    params.seed = 7
    with pytest.raises(ValueError, match="sampling settings changed"):
        asyncio.run(driver.sample_schedule(engine, plan, root, params, assemble=save_synthetic))
    assert engine.actions == []


from tests.unit.test_matched_attention_live import wrapped  # noqa: F401 -- real wrapper with injected CPU kernels
from tests.unit.test_matched_attention_probe import call  # noqa: F401 -- shared simulated operand fixture


@pytest.fixture
def assembled_intervention(prepared, request):
    """Real wrapper/core files join real journals; GPU kernels/model forwards are explicit fixtures."""
    from prime_rl.utils.matched_attention_probe import load_trainer_reference

    root, plan, _ = prepared
    args, _, observer, original, parameters = request.getfixturevalue("wrapped")
    driver.probe_for(plan, "english")["prompt_token_ids"] = [4, 8, 9]
    driver.write_json(root / "plan.json", plan)
    checkpoint = capture.digest(plan["checkpoints"]["A"]["files"])

    def begin(journal, row, sampler):
        payload = {**row, "sequence_lengths": [3], "token_ids": [4, 8, 9]}
        if sampler:
            payload["cache_reset"] = {"repeat_id": row["repeat_id"], "acknowledged": True}
        journal.start_forward(payload)
        details = {**row, "cache_reset": payload.get("cache_reset")}
        if sampler:
            details.update(loaded_generation=1, load_nonce="sha256:simulated")
        return capture.forward_observation_context(journal, **details)

    def evidence(folder, context, event, values, *, sampler, layers):
        identity = {k: context[k] for k in ("plan", "phase", "checkpoint", "policy_version")}
        hidden_values = {
            "input_ids": values["input_ids"],
            "positions": values["positions"],
            "norm_output": torch.ones((3, 4096) if sampler else (1, 3, 4096)),
            "decoder1_input": torch.ones((3, 4096) if sampler else (1, 3, 4096)),
        }
        hidden = folder / "forward-000001.json"
        tensor_record(
            hidden,
            {"forward_completed": True, "capture_error": None, "identity": identity, "forward_context": context},
            hidden_values,
        )
        layer1 = folder / "layer1.json"
        tensor_record(
            layer1,
            {"forward_context": context, "boundary": "decoder_layer1_input"},
            {"layer1_input": hidden_values["decoder1_input"]},
        )
        observations = []
        for layer in layers:
            path = folder / "attention" / f"attention-00000{layer + 1}-layer-{layer}.json"
            tensor_record(
                path,
                {
                    **event,
                    "schema_version": 1,
                    "kind": "prime_rl_attention_operand_observation",
                    "attention_returned": True,
                    "identity": identity,
                    "forward_context": context,
                    "sampler": sampler,
                    "layer": layer,
                    "hidden_forward_record": hidden.name,
                },
                values,
            )
            observations.append(str(path))
        return {
            "hidden_record": str(hidden),
            "layer1_record": str(layer1),
            "attention_records": observations,
            "wrapper_restored": True,
        }

    trainer_journal = capture.Journal(plan, "fixed", "trainer", "trainer-0", root=root / "journals")
    trainer_journal.begin("load", {"checkpoint": checkpoint})
    trainer_journal.loaded(checkpoint, {"simulation": True})
    tr = driver.schedule(plan, "trainer")[0]
    ctx = begin(trainer_journal, tr, False)
    tev, tvalues = args["reference"]
    te = evidence(root / "actual-trainer-fixture", ctx, tev, tvalues, sampler=False, layers=(0, 1))
    trainer_journal.emit("scored", {"scores": [None, -1.0, -1.0]})
    trainer_journal.end_forward()
    trainer_journal.file.close()
    trainer_path = driver.assemble_forward(
        plan, root, tr, ctx, [None, -1.0, -1.0], te, {"use_cache": False}, trainer_journal.path
    )
    fresh = driver.load_forward(trainer_path)
    observer.reference = load_trainer_reference(
        fresh["attention_records"]["0"], root / "plan.json", trainer_journal.path
    )

    journal = capture.Journal(plan, "fixed", "sampler", "sampler-0", root=root / "journals")
    journal.begin("load", {"checkpoint": checkpoint})
    journal.loaded(checkpoint, {"simulation": True})
    rows = {r["label"]: r for r in driver.schedule(plan, "sampler") if r["case_id"] == "english"}
    native = rows["N1"]
    nctx = begin(journal, native, True)
    args["native_call"]()
    native_values = {**{k: v.clone() for k, v in args["tensors"].items()}, "output": args["output"].clone()}
    ne = evidence(root / "actual-native-fixture", nctx, args["event"], native_values, sampler=True, layers=(0, 1))
    journal.emit("scored", {"scores": [None, -1.0, -1.0]})
    journal.end_forward()
    native_path = driver.assemble_forward(
        plan, root, native, nctx, [None, -1.0, -1.0], ne, {"simulation": True}, journal.path
    )

    arm = getattr(request, "param", "shadow")
    shadow = rows["A1" if arm == "shadow" else "B1"]
    actx = begin(journal, shadow, True)
    observer.arm = arm
    observer.context = actx
    args["event"]["forward_context"] = actx
    observer.directory = root / "actual-shadow-fixture/attention"
    observer.directory.mkdir(parents=True)
    observer._sampler_forward(0, original)(*parameters)
    dispatch_path = observer.directory / "layer-zero-dispatch.json"
    dispatch = driver.read(dispatch_path)
    ae = evidence(observer.directory.parent, actx, args["event"], native_values, sampler=True, layers=(1,))
    ae.update(
        probe_record=str(observer.probe_record),
        callback_qualification={
            "qualified": False,
            "record": str(dispatch_path),
            "sha256": capture.file_digest(dispatch_path),
            **dispatch,
        },
    )
    journal.emit("scored", {"scores": [None, -1.0, -1.0]})
    journal.end_forward()
    journal.file.close()
    return root, plan, shadow, actx, ae, journal.path, native_path


@pytest.mark.parametrize("assembled_intervention", ["shadow", "matched"], indirect=True)
def test_actual_cpu_wrapper_core_and_native_assembly_have_same_logical_inventory(assembled_intervention):
    from prime_rl.utils.matched_attention_probe import compare_forward_repeats

    root, plan, row, context, end, journal, native_path = assembled_intervention
    shadow_path = driver.assemble_forward(
        plan, root, row, context, [None, -1.0, -1.0], end, {"simulation": True}, journal
    )
    native, shadow = driver.load_forward(native_path), driver.load_forward(shadow_path)
    assert native["tensors"].keys() == shadow["tensors"].keys()
    assert compare_forward_repeats(native, shadow)["byte_exact"] is (row["arm"] == "shadow")
    assert shadow["simulation"] is True and shadow["native_callback_qualified"] is False
    assert any(path.endswith("layer-zero-call.json") for path in shadow["evidence_sha256"])


@pytest.mark.parametrize(
    "fault",
    [
        "trainer-reference",
        "call-record",
        "core-link",
        "arm",
        "dispatch-fields",
        "mixed-lineage",
        "call-layer",
        "probe-layer",
    ],
)
def test_actual_cpu_intervention_assembly_rejects_broken_receipt_joins(assembled_intervention, fault):
    root, plan, row, context, end, journal, _ = assembled_intervention
    callback = end["callback_qualification"]
    core = Path(end["probe_record"])
    if fault in ("trainer-reference", "core-link", "arm", "probe-layer"):
        report = driver.read(core)
        if fault == "arm":
            report["arm"] = "matched"
        elif fault == "probe-layer":
            report["layer"] = 1
        else:
            report["trainer_evidence"]["observation"] = "0" * 64
        driver.write_json(core, report)
        if fault != "core-link":
            dispatch = driver.read(callback["record"])
            dispatch["core_record_sha256"] = capture.file_digest(core)
            driver.write_json(callback["record"], dispatch)
            end["callback_qualification"] = {
                "qualified": False,
                "record": callback["record"],
                "sha256": capture.file_digest(callback["record"]),
                **dispatch,
            }
    elif fault == "call-layer":
        call = driver.read(callback["call_record"])
        call["native_operand_event"]["layer"] = 1
        driver.write_json(callback["call_record"], call)
        dispatch = driver.read(callback["record"])
        dispatch["call_record_sha256"] = capture.file_digest(callback["call_record"])
        driver.write_json(callback["record"], dispatch)
        end["callback_qualification"] = {
            "qualified": False,
            "record": callback["record"],
            "sha256": capture.file_digest(callback["record"]),
            **dispatch,
        }
    elif fault == "call-record":
        p = Path(callback["call_record"])
        p.write_text("{}")
    elif fault == "dispatch-fields":
        callback["callback_source_verified"] = True
    else:
        plan["simulation"] = False
    with pytest.raises(ValueError):
        driver.assemble_forward(plan, root, row, context, [None, -1.0, -1.0], end, {"simulation": True}, journal)


def test_attempt_cannot_run_twice_or_overwrite_prior_process_evidence(prepared):
    root, plan, request = prepared
    commands = {role: [sys.executable, "-c", "print('first owner')"] for role in ("trainer", "sampler")}
    driver.run(request, root, plan, commands=commands)
    names = ["run-started.json", "processes.json", "trainer.log", "sampler.log"]
    before = {name: (root / name).read_bytes() for name in names}
    with pytest.raises(FileExistsError):
        driver.run(request, root, plan, commands=commands)
    assert before == {name: (root / name).read_bytes() for name in names}


def test_existing_attempt_claim_fails_before_start_or_process_receipt_write(prepared):
    root, plan, request = prepared
    (root / "run-started.json").write_text("another controller owns this attempt\n")
    with pytest.raises(FileExistsError):
        driver.run(
            request,
            root,
            plan,
            commands={role: [sys.executable, "-c", "raise SystemExit(99)"] for role in ("trainer", "sampler")},
        )
    assert not (root / "processes.json").exists()
    assert not list(root.glob("*.log"))
    assert (root / "run-started.json").read_text() == "another controller owns this attempt\n"


@pytest.mark.parametrize("field,value", [("phase", "reloaded"), ("role", "trainer"), ("engine_id", "sampler-1")])
def test_original_sampling_rejects_other_journal_scope(prepared, field, value):
    _, plan, _ = prepared
    original = Path(plan["original_capture"])
    path = original / "journals/fixed.sampler.sampler-0.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    events[0]["payload"][field] = value
    previous = None
    for event in events:
        event["previous"] = previous
        event["receipt"] = capture.digest({k: v for k, v in event.items() if k != "receipt"})
        previous = event["receipt"]
    path.write_text("".join(json.dumps(event) + "\n" for event in events))
    with pytest.raises(ValueError, match="sampler journal differs"):
        driver.original_sampling(original, driver.read(original / "plan.json"))
