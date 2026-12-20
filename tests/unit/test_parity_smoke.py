"""Native config/transport preparation and failed-process ownership on CPU."""

import copy
import json
import os
import subprocess
import urllib.error
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from prime_rl.utils import parity_smoke as smoke


@pytest.fixture
def request_data(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    for key in ("A", "B"):
        path = tmp_path / key
        path.mkdir()
        (path / "config.json").write_text("{}")
        (path / "model.safetensors").write_bytes(key.encode())
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "alpha": 1, "beta": 2, "gamma": 3}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
    fast.chat_template = "{{ messages }}"
    fast.save_pretrained(tmp_path / "tokenizer")
    (tmp_path / "trainer.toml").write_text(
        '[model]\nname="unused"\nseq_len=256\ncompile="None"\nimpl="hf"\nattn="flash_attention_2"\noptim_cpu_offload=false\nep=1\n'
    )
    (tmp_path / "inference.toml").write_text(
        'enable_prefix_caching=true\n[model]\nname="unused"\ndtype="bfloat16"\nenforce_eager=true\nmax_model_len=256\ntool_call_parser="None"\nreasoning_parser="None"\n[vllm_extra]\nattention_backend="TRITON_ATTN"\nenable_chunked_prefill=false\nlogprobs_mode="raw_logprobs"\n'
    )
    tolerance = {
        "review_reference": "CPU TEST ONLY",
        "rationale": "No GPU qualification",
        "min_cases": 4,
        "min_tokens_per_case": 16,
        "logprob_floor": -100,
        "limits": {
            "mean_abs_delta": 0.001,
            "p99_abs_delta": 0.001,
            "max_abs_delta": 0.001,
            "mean_pointwise_k3_fp64": 0.001,
        },
    }
    rollout_tolerance = copy.deepcopy(tolerance)
    rollout_tolerance["limits"]["mean_sampled_action_k3_fp64"] = rollout_tolerance["limits"].pop(
        "mean_pointwise_k3_fp64"
    )
    facts = {
        "environment_manifest": "sha256:" + "e" * 64,
        "container": "sha256:" + "c" * 64,
        "producer_revision": "a" * 40,
        "site": "CPU TEST ONLY",
        "hardware": {"kind": "test double"},
    }
    return {
        "schema_version": 1,
        "checkpoints": {key: str(tmp_path / key) for key in ("A", "B")},
        "trainer": str(tmp_path / "trainer.toml"),
        "inference": str(tmp_path / "inference.toml"),
        "tokenizer": str(tmp_path / "tokenizer"),
        "port": 18680,
        "devices": {"trainer": [0, 1, 2, 3], "sampler": [4, 5, 6, 7]},
        "cases": [{"id": str(i), "prompt": "alpha " * 180, "continuation": "beta " * 20} for i in range(4)],
        "completion_tokens": 32,
        "runtime": {role: copy.deepcopy(facts) for role in ("trainer", "sampler")},
        "simulation": True,
        "profile": "smoke",
        "tolerances": {"fixed": tolerance, "rollout": rollout_tolerance},
        "timeout_seconds": 30,
        "seed": 42,
    }


def restore_permissions(path):
    for p in path.rglob("*"):
        p.chmod(0o700 if p.is_dir() else 0o600)


@pytest.fixture
def prepared(request_data, tmp_path):
    output = tmp_path / "out"
    plan = smoke.prepare(request_data, output)
    yield request_data, output, plan
    restore_permissions(output)


def test_native_preparation_uses_configs_and_isolated_readonly_copies(prepared):
    request, root, plan = prepared
    assert plan["simulation"] is True and len(plan["phases"]["fixed"]["probes"]) == 4
    for role in ("trainer", "sampler"):
        assert plan["runtime"][role]["producer_revision"] == request["runtime"][role]["producer_revision"]
    assert plan["runtime"]["sampler"]["effective_config"]["native_inference_config"]["output_dir"] == str(
        root / "sampler"
    )
    effective = json.loads((root / "effective-configs.json").read_text())
    for phase, config in effective["trainers"].items():
        assert config["max_steps"] == 1 and config["optim"]["lr"] == 0
        assert config["enable_token_export"] and config["ckpt"] is None
        assert (root / phase / "run_default/control/orch.toml").is_file()
    assert plan["runtime"]["trainer"]["effective_config"]["native_model_config"]["seq_len"] == 256
    assert plan["runtime"]["sampler"]["effective_config"]["tp_size"] == 4
    assert plan["tokenizer_asset"]["directory"] == str(root / "tokenizer")
    original_tokenizer = Path(request["tokenizer"]) / "tokenizer.json"
    assert original_tokenizer.stat().st_ino != (root / "tokenizer/tokenizer.json").stat().st_ino
    for key in ("A", "B"):
        original = Path(request["checkpoints"][key]) / "model.safetensors"
        copied = root / key / "model.safetensors"
        assert original.stat().st_ino != copied.stat().st_ino
        assert original.stat().st_mode & 0o200 and not copied.stat().st_mode & 0o222
    with pytest.raises(ValueError, match="fresh"):
        smoke.prepare(request, root)


@pytest.mark.parametrize("blas_preference", [None, "cublas"])
def test_shared_fa2_native_option_propagates_without_touching_training_controls(
    request_data, tmp_path, blas_preference
):
    import tomllib

    import tomli_w

    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.utils.shared_fa2_parity import diagnostic_options

    request_data["devices"]["sampler"] = [4]
    if blas_preference is not None:
        request_data["diagnostic_blas_preference"] = blas_preference
        request_data["diagnostic_sampler_linear"] = "torch"
    options = {"provider_sha256": "a" * 64, "interface_sha256": "b" * 64}
    config_path = Path(request_data["inference"])
    config = tomllib.loads(config_path.read_text())
    config.update(enable_prefix_caching=False, preserve_hf_qwen3_ops=True, shared_fa2_diagnostic=options)
    config["vllm_extra"]["model_impl"] = "transformers"
    config_path.write_text(tomli_w.dumps(config))
    root = tmp_path / "shared"
    plan = smoke.prepare(request_data, root)
    assert diagnostic_options(plan) == options
    assert plan.get("diagnostic_blas_preference") == blas_preference
    assert plan.get("diagnostic_sampler_linear") == ("torch" if blas_preference else None)
    for role in ("trainer", "sampler"):
        assert plan["runtime"][role]["effective_config"].get("diagnostic_blas_preference") == blas_preference
    effective = json.loads((root / "effective-configs.json").read_text())
    native = InferenceConfig.model_validate(effective["inference"])
    assert native.to_vllm().additional_config["shared_fa2_diagnostic"] == options
    for phase, trainer in effective["trainers"].items():
        assert trainer["model"]["optimization_dtype"] == trainer["model"]["reduce_dtype"] == "float32"
        assert trainer["model"]["compute_dtype"] == "bfloat16"
        assert (
            plan["phases"][phase]["tolerance"]
            == request_data["tolerances"]["rollout" if phase == "rollout" else "fixed"]
        )
    for key, value in (("enable_prefix_caching", True), ("enable_fp32_lm_head", False)):
        with pytest.raises(ValueError, match="Shared FA2"):
            InferenceConfig.model_validate({**config, key: value})
    config["shared_fa2_diagnostic"]["provider_sha256"] = "unpinned"
    with pytest.raises(ValueError):
        InferenceConfig.model_validate(config)
    restore_permissions(root)


@pytest.mark.parametrize(
    "change",
    [
        "overlap",
        "bad_devices",
        "bad_schema",
        "bad_profile",
        "bad_port",
        "bad_budget",
        "missing_review",
        "nan",
        "insufficient_cases",
    ],
)
def test_invalid_request_fails_before_writing(request_data, tmp_path, change):
    if change == "overlap":
        request_data["devices"]["sampler"] = [0]
    elif change == "bad_devices":
        request_data["devices"]["trainer"] = [True]
    elif change == "bad_schema":
        request_data["schema_version"] = 2
    elif change == "bad_profile":
        request_data["profile"] = "arbitrary-description"
    elif change == "bad_port":
        request_data["port"] = 1
    elif change == "bad_budget":
        request_data["timeout_seconds"] = float("inf")
    elif change == "missing_review":
        request_data["tolerances"]["fixed"]["review_reference"] = ""
    elif change == "nan":
        request_data["tolerances"]["fixed"]["limits"]["max"] = float("nan")
    else:
        request_data["tolerances"]["fixed"]["min_cases"] = 5
    with pytest.raises(ValueError):
        smoke.prepare(request_data, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("role", ["trainer", "sampler"])
@pytest.mark.parametrize(
    "revision",
    [None, 123, {}, "", "a" * 39, "a" * 41, "A" * 40, "g" * 40, "a" * 40 + "\n", "a" * 40 + "+shared-fa2:" + "b" * 64],
)
def test_invalid_producer_revision_rejects_before_snapshot_or_runtime_projection(
    request_data, tmp_path, role, revision
):
    request_data["runtime"][role]["producer_revision"] = revision
    request_data["tokenizer"] = str(tmp_path / "absent-tokenizer")
    output = tmp_path / "invalid-revision"
    message = role + " producer_revision must be an exact 40-character"
    with pytest.raises(ValueError, match=message):
        smoke.prepare(request_data, output)
    assert not output.exists()
    with pytest.raises(ValueError, match=message):
        smoke.runtime_profiles(request_data["runtime"], {}, {}, {})


@pytest.mark.parametrize("layers", [[], [0, 1]])
def test_hidden_observer_request_is_propagated_without_changing_science(request_data, tmp_path, layers):
    request = copy.deepcopy(request_data)
    request["capture_hidden_vectors"] = True
    request["capture_attention_layers"] = layers
    if not layers:
        request["capture_block0_positions"] = [0, 17]
    plan = smoke.prepare(request, tmp_path / "observed")
    assert plan["capture_hidden_vectors"] is True
    assert plan.get("capture_attention_layers", []) == layers
    assert plan.get("capture_block0_positions", []) == ([] if layers else [0, 17])
    assert all(
        phase["tolerance"] == request["tolerances"]["rollout" if key == "rollout" else "fixed"]
        for key, phase in plan["phases"].items()
    )


@pytest.mark.parametrize("value", [None, 1, "true"])
def test_hidden_observer_request_requires_boolean_before_writes(request_data, tmp_path, value):
    request = copy.deepcopy(request_data)
    request["capture_hidden_vectors"] = value
    with pytest.raises(ValueError, match="must be boolean"):
        smoke.prepare(request, tmp_path / "invalid-hidden")
    assert not (tmp_path / "invalid-hidden").exists()


@pytest.mark.parametrize("change", ["short", "duplicate", "count", "budget", "empty_continuation"])
def test_probe_coverage_and_single_sequence_packing(request_data, change):
    cases = request_data["cases"]
    if change == "short":
        cases[0]["prompt"] = "alpha"
    elif change == "duplicate":
        cases[1]["id"] = cases[0]["id"]
    elif change == "count":
        cases.pop()
    elif change == "empty_continuation":
        cases[0]["continuation"] = ""
    with pytest.raises(ValueError):
        smoke.build_probes(NS(encode=lambda text, **_: text.split()), cases, 256, 4, 200 if change == "budget" else 32)


def test_snapshot_missing_or_mutating_source(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    with pytest.raises(ValueError, match="safetensors"):
        smoke.snapshot(source, tmp_path / "missing")
    (source / "config.json").write_text("{}")
    (source / "sub").mkdir()
    (source / "sub/weights.safetensors").write_bytes(b"old")
    original = smoke.shutil.copyfile

    def mutate(left, right):
        original(left, right)
        if left.suffix == ".safetensors":
            left.write_bytes(b"new")

    monkeypatch.setattr(smoke.shutil, "copyfile", mutate)
    with pytest.raises(ValueError, match="changed"):
        smoke.snapshot(source, tmp_path / "changed")
    monkeypatch.setattr(smoke.shutil, "copyfile", original)
    smoke.snapshot(source, tmp_path / "ok")
    restore_permissions(tmp_path)


def test_native_sender_replays_actual_journal_probabilities(prepared):
    import msgspec

    from prime_rl.transport import TrainingBatch

    request, root, plan = prepared
    for phase in ("fixed", "rollout"):
        records = []
        for probe in plan["phases"][phase]["probes"]:
            tokens = probe["prompt_token_ids"] + ([3] * 20 if phase == "rollout" else [])
            records.append(
                {
                    "event": "sampler_record",
                    "payload": {
                        "case_id": probe["case_id"],
                        "token_ids": tokens,
                        "logprobs": [None] + [-1.0] * (len(tokens) - 1),
                    },
                }
            )
        path = root / "sampler.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in records))
        smoke.send_batch(plan, phase, path, root)
        batch = msgspec.msgpack.decode(
            (root / phase / "run_default/rollouts/step_1/train_rollouts.bin").read_bytes(), type=TrainingBatch
        )
        assert batch.step == 1 and len(batch.examples) == 4
        assert batch.examples[0].logprobs[0] == 0.0 and batch.examples[0].logprobs[-1] == -1.0
        assert sum(batch.examples[0].mask) == 20
        path.write_text("")
        with pytest.raises(ValueError, match="missing/duplicate"):
            smoke.send_batch(plan, phase, path, root)
        records[0]["payload"]["logprobs"][-1] = None
        path.write_text("\n".join(json.dumps(r) for r in records))
        with pytest.raises(ValueError, match="probabilities"):
            smoke.send_batch(plan, phase, path, root)


@pytest.mark.parametrize(
    "failure", [None, "retry", "foreign_server", "trainer", "startup", "spawn", "timeout", "cleanup", "http_error"]
)
def test_owned_processes_retained_on_success_and_failure(prepared, monkeypatch, failure):
    request, root, plan = prepared
    processes = []
    status_calls = 0

    class Process:
        def __init__(self, argv, **kwargs):
            if failure == "spawn":
                raise OSError("cannot launch")
            self.pid = 100 + len(processes)
            self.returncode = None
            self.argv = argv
            self.args = argv
            processes.append(self)
            kwargs["stdout"].write(b"retained native process log\n")
            assert kwargs["start_new_session"]
            assert "PRIME_RL_PARITY_PLAN" in kwargs["env"]

        def poll(self):
            if failure == "startup" and self.pid == 100:
                self.returncode = 1
            return self.returncode

        def wait(self, timeout):
            if failure == "timeout" and self.pid != 100 and self.returncode is None:
                raise subprocess.TimeoutExpired(self.argv, timeout)
            self.returncode = 1 if failure == "trainer" and self.pid != 100 else 0
            return self.returncode

    def stop_group(pid, sig):
        if failure == "cleanup" and pid == 100:
            raise PermissionError("injected cleanup failure")
        next(p for p in processes if p.pid == pid).returncode = -sig

    def http(base, path, payload=None, **kwargs):
        nonlocal status_calls
        if path == "/parity/status":
            status_calls += 1
            if failure == "retry" and status_calls == 1:
                raise urllib.error.URLError("starting")
            if failure == "http_error":
                raise urllib.error.HTTPError(base, 404, "wrong service", {}, None)
            return (
                {"enabled": False}
                if failure == "foreign_server"
                else {"enabled": True, "plan": smoke.capture.digest(plan)}
            )
        if path == "/parity/update_weights":
            assert payload["plan"] == smoke.capture.digest(plan)
            return {"status": "ok"}
        assert path == "/inference/v1/generate" and payload["sampling_params"]["temperature"] == 1
        return {}

    monkeypatch.setattr(smoke.subprocess, "Popen", Process)
    monkeypatch.setattr(smoke, "require_rocm", lambda: None)
    monkeypatch.setattr(smoke, "peek_exit", lambda p: p.poll())
    monkeypatch.setattr(smoke, "wait_owned", lambda p, timeout: p.wait(timeout))
    monkeypatch.setattr(smoke.os, "killpg", stop_group)
    monkeypatch.setattr(smoke, "request_json", http)
    monkeypatch.setattr(smoke.time, "sleep", lambda _: None)
    monkeypatch.setattr(smoke, "send_batch", lambda *args: None)
    if failure not in (None, "retry"):
        with pytest.raises((ValueError, OSError, subprocess.TimeoutExpired)):
            smoke.run(request, root, plan)
    else:
        assert smoke.run(request, root, plan)["status"] == "captured"
    receipt = json.loads((root / "processes.json").read_text())
    assert receipt["simulation"] is True
    assert all(p["returncode"] is not None for p in receipt["processes"] if "cleanup_error" not in p)
    assert receipt["status"] == (
        "captured" if failure in (None, "retry") else "cleanup_failed" if failure == "cleanup" else "failed"
    )
    assert len(processes) == (
        4
        if failure in (None, "retry", "cleanup")
        else 0
        if failure == "spawn"
        else 1
        if failure in ("foreign_server", "startup", "http_error")
        else 2
    )


def test_environment_uses_one_selector(monkeypatch):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "4,5,6,7")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("PYTHONPATH", "/pinned/native/src:/pinned/corrected-fa2")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/pinned/rocm/lib")
    monkeypatch.setenv("FLASH_ATTENTION_TRITON_AMD_ENABLE", "FALSE")
    parent = os.environ.copy()
    env = smoke.devices_environment([0, 1])
    assert "CUDA_VISIBLE_DEVICES" not in env and "HIP_VISIBLE_DEVICES" not in env
    assert env["ROCR_VISIBLE_DEVICES"] == "4,5"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    changed_keys = {
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
        "PYTHONDONTWRITEBYTECODE",
    }
    assert {k: v for k, v in env.items() if k not in changed_keys} == {
        k: v for k, v in parent.items() if k not in changed_keys
    }
    assert dict(os.environ) == parent
    with pytest.raises(ValueError, match="outside"):
        smoke.devices_environment([4])
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "9")
    with pytest.raises(ValueError, match="conflicting"):
        smoke.devices_environment([0])


def test_http_empty_health_and_json(monkeypatch):
    import io

    for content, expected in ((b"", None), (b'{"status":"ok"}', {"status": "ok"})):
        monkeypatch.setattr(smoke.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(content))
        assert smoke.request_json("http://localhost", "/health") == expected


def test_stop_escalates_only_owned_group(monkeypatch):
    signals = []

    class Process:
        pid = 123
        calls = 0

        def poll(self):
            return None

        def wait(self, timeout):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("fixture", timeout)

    monkeypatch.setattr(smoke.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    monkeypatch.setattr(smoke, "wait_owned", lambda p, timeout: p.wait(timeout))
    smoke.stop(Process())
    assert signals == [(123, smoke.signal.SIGTERM), (123, smoke.signal.SIGKILL)]


@pytest.mark.parametrize("call", [1, 2])
def test_cleanup_handles_group_exit_race(monkeypatch, call):
    count = 0

    def gone(*args):
        nonlocal count
        count += 1
        if count == call:
            raise ProcessLookupError()

    monkeypatch.setattr(smoke.os, "killpg", gone)
    monkeypatch.setattr(smoke, "wait_owned", lambda p, timeout: p.wait(timeout=timeout))
    smoke.stop(NS(pid=123, wait=lambda **kwargs: 0))


def test_actual_owned_process_is_not_reaped_before_cleanup():
    import sys

    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(.05); raise SystemExit(7)"], start_new_session=True
    )
    try:
        assert smoke.wait_owned(process, 5) == 7
        assert process.returncode is None  # waitid(WNOWAIT) keeps the PID reserved.
        assert smoke.peek_exit(process) == 7
    finally:
        smoke.stop(process)
    assert process.returncode == 7
    smoke.stop(process)


@pytest.mark.parametrize("signum", [smoke.signal.SIGINT, smoke.signal.SIGTERM, smoke.signal.SIGALRM])
def test_owned_spawn_registers_before_pending_shutdown(tmp_path, monkeypatch, signum):
    import threading

    processes, receipts = [], []
    log_streams = []
    ready, finished = threading.Event(), threading.Event()

    def receiver():
        smoke.signal.pthread_sigmask(smoke.signal.SIG_UNBLOCK, {signum})
        ready.set()
        finished.wait(5)

    thread = threading.Thread(target=receiver)
    thread.start()
    assert ready.wait(5)

    class Shutdown(BaseException):
        pass

    def handler(received, frame):
        assert received == signum and len(processes) == len(receipts) == 1
        assert receipts[0]["pid"] == processes[0].pid and log_streams[0].closed
        raise Shutdown

    def spawn(argv, **kwargs):
        log_streams.append(kwargs["stdout"])
        assert signum in smoke.signal.pthread_sigmask(smoke.signal.SIG_BLOCK, [])
        os.kill(os.getpid(), signum)
        return NS(pid=12345)

    monkeypatch.setattr(smoke.subprocess, "Popen", spawn)
    previous = smoke.signal.signal(signum, handler)
    try:
        with pytest.raises(Shutdown):
            smoke.start_owned("worker", ["/unused"], "sampler", {}, tmp_path, processes, receipts)
    finally:
        smoke.signal.signal(signum, previous)
        finished.set()
        thread.join(5)


def test_shutdown_deferral_nests_and_restores_on_exception():
    signal = smoke.signal
    seen = []
    original_mask = signal.pthread_sigmask(signal.SIG_BLOCK, [])
    handler = lambda signum, frame: seen.append(signum)
    original = signal.signal(signal.SIGTERM, handler)
    try:
        with pytest.raises(ValueError, match="body failure"):
            with smoke.blocked_shutdown_signals():
                with smoke.blocked_shutdown_signals():
                    os.kill(os.getpid(), signal.SIGTERM)
                assert not seen
                raise ValueError("body failure")
        assert seen == [signal.SIGTERM]
        assert signal.getsignal(signal.SIGTERM) is handler
        assert signal.pthread_sigmask(signal.SIG_BLOCK, []) == original_mask
    finally:
        signal.signal(signal.SIGTERM, original)


def test_shutdown_deferral_restores_all_handlers_when_replay_raises():
    signal = smoke.signal

    def handler(signum, frame):
        raise KeyboardInterrupt

    original = signal.signal(signal.SIGINT, handler)
    before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM)}
    original_mask = signal.pthread_sigmask(signal.SIG_BLOCK, [])
    try:
        with pytest.raises(KeyboardInterrupt):
            with smoke.blocked_shutdown_signals():
                os.kill(os.getpid(), signal.SIGINT)
        assert {sig: signal.getsignal(sig) for sig in before} == before
        assert signal.pthread_sigmask(signal.SIG_BLOCK, []) == original_mask
    finally:
        signal.signal(signal.SIGINT, original)


@pytest.mark.parametrize("disposition", ["SIG_DFL", "SIG_IGN"])
def test_shutdown_deferral_preserves_default_and_ignored_signals(tmp_path, disposition):
    import sys

    marker = tmp_path / "cleanup.txt"
    script = (
        "import os,signal,sys; from pathlib import Path; "
        "from prime_rl.utils.parity_smoke import blocked_shutdown_signals\n"
        f"signal.signal(signal.SIGTERM, signal.{disposition})\n"
        "with blocked_shutdown_signals():\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
        "    Path(sys.argv[1]).write_text('cleanup completed')\n"
    )
    result = subprocess.run([sys.executable, "-c", script, str(marker)], capture_output=True, timeout=10)
    assert result.returncode == (-smoke.signal.SIGTERM if disposition == "SIG_DFL" else 0), result.stderr
    assert marker.read_text() == "cleanup completed"


def test_owned_child_has_own_group_and_unblocked_signals(tmp_path):
    import sys

    processes, receipts = [], []
    script = (
        "import json,os,signal; print(json.dumps({"
        "'own_group':os.getpgrp()==os.getpid(),"
        "'signals':list(signal.pthread_sigmask(signal.SIG_BLOCK, []))}))"
    )
    process = smoke.start_owned(
        "worker", [sys.executable, "-c", script], "sampler", os.environ.copy(), tmp_path, processes, receipts
    )
    try:
        assert smoke.wait_owned(process, 5) == 0 and process.returncode is None
    finally:
        smoke.stop(process)
    assert json.loads((tmp_path / "worker.log").read_text()) == {"own_group": True, "signals": []}
    assert processes == [process] and receipts[0]["pid"] == process.pid


def test_explicit_journal_root_does_not_enable_parity(tmp_path, monkeypatch):
    monkeypatch.delenv(smoke.capture.ENV, raising=False)
    monkeypatch.setenv("PRIME_RL_PARITY_OUTPUT", str(tmp_path / "unused"))
    plan = {"kind": "prime_rl_matched_attention_plan", "simulation": True, "phases": {"fixed": {"policy_version": 0}}}
    journal = smoke.capture.Journal(plan, "fixed", "sampler", "sampler-0", root=tmp_path / "explicit")
    try:
        assert journal.path.parent == tmp_path / "explicit"
        assert smoke.capture.settings() is None and not (tmp_path / "unused").exists()
        assert json.loads(journal.path.read_text())["payload"]["plan"] == smoke.capture.digest(plan)
    finally:
        journal.file.close()


def test_actual_owned_process_timeout_and_signal_status():
    import sys

    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        assert smoke.peek_exit(process) is None
        with pytest.raises(subprocess.TimeoutExpired):
            smoke.wait_owned(process, 0)
        os.killpg(process.pid, smoke.signal.SIGTERM)
        assert smoke.wait_owned(process, 5) == -smoke.signal.SIGTERM
    finally:
        smoke.stop(process)


def test_runtime_and_interrupt_guards(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torch", NS(version=NS(hip=None), cuda=NS(is_available=lambda: False)))
    with pytest.raises(ValueError, match="ROCm"):
        smoke.require_rocm()
    monkeypatch.setitem(sys.modules, "torch", NS(version=NS(hip="7.2"), cuda=NS(is_available=lambda: True)))
    smoke.require_rocm()
    with pytest.raises(SystemExit, match="143"):
        smoke.interrupted(smoke.signal.SIGTERM, None)
    with pytest.raises(TimeoutError, match="budget"):
        smoke.deadline_expired(smoke.signal.SIGALRM, None)


def test_plan_bound_native_http_endpoints(monkeypatch):
    import ast
    import asyncio

    source = Path(smoke.__file__).parents[1] / "inference/vllm/server.py"
    nodes = [
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.AsyncFunctionDef) and node.name in ("parity_status", "parity_update_weights")
    ]
    scope = {
        "router": NS(get=lambda _: lambda f: f, post=lambda _: lambda f: f),
        "Request": object,
        "settings": lambda: None,
        "digest": smoke.capture.digest,
        "require": smoke.capture.require,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope)
    assert asyncio.run(scope["parity_status"]()) == {"enabled": False}
    plan = {"isolated": "native CPU endpoint check"}
    scope["settings"] = lambda: (plan, "fixed")
    assert asyncio.run(scope["parity_status"]()) == {"enabled": True, "plan": smoke.capture.digest(plan)}
    calls = []

    async def update(request):
        calls.append(request)
        return {"status": "ok"}

    scope["update_weights"] = update

    async def wrong():
        return {"plan": "wrong"}

    with pytest.raises(ValueError, match="another"):
        asyncio.run(scope["parity_update_weights"](NS(json=wrong)))
    assert not calls

    async def correct():
        return {"plan": smoke.capture.digest(plan)}

    assert asyncio.run(scope["parity_update_weights"](NS(json=correct))) == {"status": "ok"}
    assert len(calls) == 1


@pytest.mark.parametrize("setting", ["enable_hf_qwen3_rms_norm", "preserve_hf_qwen3_ops"])
def test_shared_server_argument_translation_preserves_enabled_model_operations(setting):
    """Exercise argument translation; the installed vLLM parser is a runtime check."""
    import ast
    from typing import Any

    source = Path(smoke.__file__).parents[1] / "inference/vllm/server.py"
    node = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "resolve_server_args"
    )
    validated = []
    parser = NS(parse_args=lambda args, namespace: namespace)
    scope = {
        "InferenceConfig": NS,
        "Any": Any,
        "FlexibleArgumentParser": lambda **kwargs: parser,
        "make_arg_parser": lambda value: value,
        "validate_parsed_serve_args": validated.append,
        "WORKER_EXTENSION_CLS": {"filesystem": "native.filesystem.Worker"},
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), scope)
    feature = "hf_qwen3_rms_norm" if setting == "enable_hf_qwen3_rms_norm" else "preserve_hf_qwen3_ops"
    config = NS(
        enable_hf_qwen3_rms_norm=setting == "enable_hf_qwen3_rms_norm",
        preserve_hf_qwen3_ops=setting == "preserve_hf_qwen3_ops",
        shared_fa2_diagnostic=None,
        native_bf16=None,
        weight_update_consistency="legacy",
        weight_broadcast=NS(type="filesystem"),
        to_vllm=lambda: NS(additional_config={feature: True}, model="parent"),
    )
    resolve = scope["resolve_server_args"]
    args = resolve(config, {"additional_config": {"retained_option": 7}, "model": "explicit-parent"})
    assert args.model == "explicit-parent" and args.additional_config == {feature: True, "retained_option": 7}
    assert args.worker_extension_cls == "native.filesystem.Worker" and validated == [args]
    with pytest.raises(ValueError, match="cannot disable"):
        resolve(config, {"additional_config": {feature: False}})
    assert resolve(config).additional_config == {feature: True}
    from prime_rl.utils.parity_capture import require

    options = {"provider_sha256": "a" * 64, "interface_sha256": "b" * 64}
    scope["require"] = require
    scope["settings"] = lambda: (
        {"runtime": {"sampler": {"effective_config": {"native_inference_config": {"shared_fa2_diagnostic": options}}}}},
        "fixed",
    )
    config.shared_fa2_diagnostic = NS(model_dump=lambda: options)
    config.to_vllm = lambda: NS(additional_config={feature: True, "shared_fa2_diagnostic": options})
    assert (
        resolve(config).worker_extension_cls == "prime_rl.inference.vllm.worker.shared_fa2_parity.SharedFA2ParityWorker"
    )
    with pytest.raises(ValueError, match="cannot replace shared_fa2"):
        resolve(config, {"additional_config": {"shared_fa2_diagnostic": {}}})


def test_main_and_template_in_tokenizer_config(request_data, tmp_path, monkeypatch):
    import runpy
    import sys

    root = Path(request_data["tokenizer"])
    template = root / "chat_template.jinja"
    config = json.loads((root / "tokenizer_config.json").read_text())
    config["chat_template"] = template.read_text()
    template.unlink()
    smoke.write_json(root / "tokenizer_config.json", config)
    path = tmp_path / "request.json"
    smoke.write_json(path, request_data)
    output = tmp_path / "main"
    monkeypatch.setattr(sys, "argv", ["smoke", "--request", str(path), "--output", str(output), "--prepare-only"])
    runpy.run_module("prime_rl.utils.parity_smoke", run_name="__main__")
    assert (output / "plan.json").is_file()
    restore_permissions(output)
    monkeypatch.setattr(smoke, "prepare", lambda *args: {"prepared": True})
    monkeypatch.setattr(smoke, "run", lambda request, root, plan: plan["prepared"])
    monkeypatch.setattr(sys, "argv", sys.argv[:-1])
    smoke.main()


def test_fp32_native_preparation_records_declared_compute(request_data, tmp_path):
    trainer = Path(request_data["trainer"])
    trainer.write_text(
        'matmul_precision="highest"\nenable_router_replay=false\n'
        + trainer.read_text().replace('attn="flash_attention_2"', 'attn="eager"\ncompute_dtype="float32"')
    )
    inference = Path(request_data["inference"])
    inference.write_text(
        "preserve_hf_qwen3_ops=true\nenable_fp32_lm_head=false\n"
        + inference.read_text().replace('dtype="bfloat16"', 'dtype="float32"')
    )
    output = tmp_path / "fp32"
    plan = smoke.prepare(request_data, output)
    try:
        for role in ("trainer", "sampler"):
            assert plan["runtime"][role]["effective_config"]["dtype"] == "torch.float32"
        model = plan["runtime"]["trainer"]["effective_config"]["native_model_config"]
        assert model["compute_dtype"] == model["optimization_dtype"] == model["reduce_dtype"] == "float32"
        assert model["attn"] == "eager"
    finally:
        restore_permissions(output)
