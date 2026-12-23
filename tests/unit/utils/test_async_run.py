import copy
import json
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.checkpoint import save

from prime_rl.utils import async_checkpoint_lifecycle as lifecycle
from prime_rl.utils import async_checkpoint_resume as resume
from prime_rl.utils import async_run
from prime_rl.utils import async_run_artifacts as artifacts
from prime_rl.utils import async_run_inputs as inputs
from prime_rl.utils import async_run_snapshot as snapshot
from prime_rl.utils.async_checkpoint_supervisor import supervise, verify_ports

FIXTURES = Path(__file__).parent / "fixtures/stock_async"


@pytest.fixture
def bindings(tmp_path):
    return {
        "schema": "prime-rl-stock-async-bindings-v1",
        "paths": {
            "POLICY_MODEL": str(tmp_path / "model"),
            "DATA_MATH_EN": str(tmp_path / "english"),
            "DATA_MATH_FI": str(tmp_path / "finnish"),
        },
        "runtime": {"python": sys.executable, "files": [str(tmp_path / "image.sif")], "pythonpath": []},
        "execution": {
            "site": "cpu-test",
            "backend": "rocm",
            "visible_devices": ["6", "3", "1", "5", "7", "2"],
            "devices": {"trainer": [0, 1, 2, 3], "policy-0": [4], "policy-1": [5]},
            "ports": {"policy": [8230, 8231], "rpc": [13370, 13371], "broadcast": 29531},
            "environment": {"NCCL_SOCKET_IFNAME": "eth0"},
            "timeout_seconds": 7200,
            "observation_timeout_seconds": 1800,
        },
    }


def recipe():
    return {"trainer": "trainer.toml", "orchestrator": "orchestrator.toml", "inference": "inference.toml"}


def test_recipe_preserves_native_science_and_serialized_none(bindings, tmp_path):
    before, configs = inputs.derive_configs(FIXTURES, recipe(), bindings, tmp_path / "attempt")
    for role, config in configs.items():
        expected = copy.deepcopy(before["inference" if role.startswith("policy-") else role])
        actual = config.model_dump(mode="json")
        if role.startswith("policy-"):
            for field in ("server", "data_parallel_rpc_port"):
                expected[field] = actual[field]
        else:
            expected["output_dir"] = actual["output_dir"]
            expected["weight_broadcast"]["port"] = actual["weight_broadcast"]["port"]
            if role == "orchestrator":
                expected["model"]["client"]["base_url"] = actual["model"]["client"]["base_url"]
                expected["log"]["level"] = "debug"
        assert actual == expected
        resume.write_config(tmp_path / f"{role}.toml", config)
        assert resume.read_validated_config(tmp_path / f"{role}.toml", config) == config
    assert configs["trainer"].model.compile is None
    assert configs["trainer"].model.optimization_dtype == configs["trainer"].model.reduce_dtype == "float32"


def test_whole_leaf_binding_preserves_types_and_rejects_embedded_paths():
    assert inputs.bind({"a": ["${VALUE}"]}, {"VALUE": 17}) == {"a": [17]}
    with pytest.raises(ValueError, match="whole TOML"):
        inputs.bind("prefix/${VALUE}", {"VALUE": "/model"})
    with pytest.raises(ValueError, match="Missing path"):
        inputs.bind("${UNKNOWN}", {})


@pytest.mark.parametrize("backend", ["rocm", "cuda"])
def test_allocation_slots_are_mapped_once_and_parent_device_masks_replaced(bindings, tmp_path, backend):
    bindings["execution"]["backend"] = backend
    (tmp_path / "envs").mkdir()
    env = inputs.role_environments(
        bindings, tmp_path, {"ROCR_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": "-1", "PYTHONPATH": "/old/source"}
    )
    physical = "ROCR_VISIBLE_DEVICES" if backend == "rocm" else "CUDA_VISIBLE_DEVICES"
    assert env["trainer"][physical] == "6,3,1,5"
    assert env["policy-0"][physical] == "7"
    assert all(env["orchestrator"][key] == "-1" for key in inputs.DEVICE_KEYS)
    assert "/old/source" not in env["trainer"]["PYTHONPATH"]
    if backend == "rocm":
        assert env["trainer"]["HIP_VISIBLE_DEVICES"] == "0,1,2,3"
        assert env["policy-0"]["CUDA_VISIBLE_DEVICES"] == "0"


def test_public_run_rejects_stale_or_double_mapped_inherited_allocation(bindings):
    inherited = {"ROCR_VISIBLE_DEVICES": "6,3,1,5,7,2", "HIP_VISIBLE_DEVICES": "0,1,2,3,4,5"}
    receipt = inputs.validate_allocation(bindings, inherited)
    assert receipt["visible_devices"] == ["6", "3", "1", "5", "7", "2"]
    for wrong in (
        {},
        {"ROCR_VISIBLE_DEVICES": "-1"},
        {"ROCR_VISIBLE_DEVICES": "0,1,2,3,4,5"},
        {**inherited, "HIP_VISIBLE_DEVICES": "6,3,1,5,7,2"},
    ):
        with pytest.raises(ValueError, match="allocation"):
            inputs.validate_allocation(bindings, wrong)


@pytest.mark.parametrize(
    "case",
    [
        "overlap",
        "outside",
        "duplicate_port",
        "boolean_port",
        "source_env",
        "device_env",
        "arithmetic_env",
        "unknown_field",
    ],
)
def test_bad_placement_or_environment_is_rejected(bindings, case):
    execution = bindings["execution"]
    if case == "overlap":
        execution["devices"]["policy-0"] = [0]
    elif case == "outside":
        execution["devices"]["policy-0"] = [99]
    elif case == "duplicate_port":
        execution["ports"]["broadcast"] = 8230
    elif case == "boolean_port":
        execution["ports"]["broadcast"] = True
    elif case == "source_env":
        execution["environment"]["PYTHONPATH"] = "/other"
    elif case == "device_env":
        execution["environment"]["CUDA_VISIBLE_DEVICES"] = "0"
    elif case == "arithmetic_env":
        execution["environment"]["PRIME_RL_NATIVE_BF16_ENABLE"] = "1"
    else:
        execution["typo"] = "unexpected"
    with pytest.raises(ValueError):
        inputs.validate_bindings(bindings)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE).decode().strip()


def new_repo(path):
    path.mkdir()
    git(path, "init", "-q")
    git(path, "config", "user.name", "CPU Test")
    git(path, "config", "user.email", "cpu-test@example.invalid")
    (path / "module.py").write_text("VALUE = 1\n")
    (path / "launch").write_text("#!/bin/sh\nexit 0\n")
    (path / "launch").chmod(0o755)
    (path / "link").symlink_to("module.py")
    git(path, "add", ".")
    git(path, "commit", "-qm", "fixture")
    return path


@pytest.fixture
def native_tree(tmp_path):
    root = new_repo(tmp_path / "native-git")
    yield root
    for path in [tmp_path, *tmp_path.rglob("*")]:
        if not path.is_symlink():
            path.chmod(path.stat().st_mode | 0o700)


def test_snapshot_tracks_submodules_modes_and_symlinks_but_excludes_ignored_bytecode(native_tree, tmp_path):
    dependency = new_repo(tmp_path / "dependency")
    git(native_tree, "-c", "protocol.file.allow=always", "submodule", "add", str(dependency), "deps/dependency")
    (native_tree / ".gitignore").write_text("__pycache__/\n")
    git(native_tree, "add", ".")
    git(native_tree, "commit", "-qm", "dependency")
    (native_tree / "__pycache__").mkdir()
    (native_tree / "__pycache__/module.pyc").write_bytes(b"ignored")
    identity = snapshot.snapshot_source(native_tree, tmp_path / "snapshot", git(native_tree, "rev-parse", "HEAD"))
    frozen = tmp_path / "snapshot/native"
    actual = snapshot.source_identity(frozen)
    assert actual["revision"] == identity["revision"]
    assert actual["dependencies"] == {"native/deps/dependency": git(dependency, "rev-parse", "HEAD")}
    assert (frozen / "launch").stat().st_mode & 0o111
    assert (frozen / "link").is_symlink()
    assert not (frozen / "__pycache__").exists()
    assert not (tmp_path / "snapshot").stat().st_mode & 0o222
    second = snapshot.snapshot_source(frozen, tmp_path / "second", identity["revision"])
    assert second == identity


def test_source_mutation_and_escaping_symlinks_are_rejected(native_tree, tmp_path):
    revision = git(native_tree, "rev-parse", "HEAD")
    (native_tree / "module.py").write_text("VALUE = 2\n")
    with pytest.raises(ValueError, match="Commit native"):
        snapshot.snapshot_source(native_tree, tmp_path / "bad", revision)
    git(native_tree, "checkout", "--", "module.py")
    (native_tree / "link").unlink()
    (native_tree / "link").symlink_to("../escape")
    git(native_tree, "add", "link")
    git(native_tree, "commit", "-qm", "unsafe link")
    with pytest.raises(ValueError, match="escapes"):
        snapshot.source_identity(native_tree)


def test_frozen_source_tamper_or_writable_directory_is_rejected(native_tree, tmp_path):
    snapshot.snapshot_source(native_tree, tmp_path / "snapshot", git(native_tree, "rev-parse", "HEAD"))
    frozen = tmp_path / "snapshot/native"
    frozen.chmod(0o755)
    with pytest.raises(ValueError, match="directory is writable"):
        snapshot.source_identity(frozen)
    frozen.chmod(0o555)
    file = frozen / "module.py"
    file.chmod(0o644)
    file.write_text("VALUE = 9\n")
    file.chmod(0o444)
    with pytest.raises(ValueError, match="bytes changed"):
        snapshot.source_identity(frozen)


def test_recipe_cannot_traverse_or_alias_members(tmp_path):
    with pytest.raises(ValueError, match="simple filenames"):
        async_run.safe_member(tmp_path, "../source.json")


@pytest.fixture
def completed_artifacts(bindings, tmp_path):
    _, models = inputs.derive_configs(FIXTURES, recipe(), bindings, tmp_path / "attempt")
    configs = {role: {"config": model} for role, model in models.items()}
    trainer = models["trainer"].output_dir
    output = tmp_path / "operator"
    output.mkdir()
    for role in configs:
        (output / f"{role}.log").write_text("")
    (output / "trainer.log").write_text(
        "\n".join(f"Step {step} | time | Loss 1.0" for step in range(1, 5)) + "\nRL trainer finished!\n"
    )
    (output / "orchestrator.log").write_text(
        "Updated weights to step 1 in 1s\nUpdated weights to step 2 in 1s\nOrchestrator step loop done in 1s\nOrchestrator finished.\n"
    )
    for step in range(1, 5):
        directory = trainer / f"run_default/token_exports/step_{step}"
        directory.mkdir(parents=True)
        (directory / "STABLE").touch()
        for rank in range(4):
            (directory / f"rank_{rank}.jsonl").write_text('{"token_ids":[1,2]}\n')
    save({"app": {"model": {"weight": torch.ones(2)}}}, checkpoint_id=trainer / "checkpoints/step_4/trainer")
    weights = trainer / "weights/step_4"
    weights.mkdir(parents=True)
    (weights / "STABLE").touch()
    (weights / "config.json").write_text("{}")
    (weights / "model.safetensors").write_bytes(b"artifact-presence-fixture-not-equivalence")
    traces = trainer / "run_default/rollouts/step_4/train/all"
    traces.mkdir(parents=True)
    (traces / "traces.jsonl").write_text('{"id":"fixture"}\n')
    return configs, output


def test_completion_requires_all_rank_exports_and_real_terminal_markers(completed_artifacts):
    configs, output = completed_artifacts
    result = artifacts.collect_completion(configs, output, [])
    assert result["optimizer_steps"] == [1, 2, 3, 4]
    assert result["qualification"] is False
    missing = Path(next(iter(result["token_exports"]["2"])))
    missing.unlink()
    with pytest.raises(ValueError, match="trainer-rank"):
        artifacts.collect_completion(configs, output, [])


def test_checkpoint_truncation_is_not_success(completed_artifacts):
    configs, output = completed_artifacts
    result = artifacts.collect_completion(configs, output, [])
    checkpoint = Path(result["optimizer_checkpoint"]["path"]) / "trainer"
    payload = next(checkpoint.glob("*.distcp"))
    payload.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="truncated"):
        artifacts.collect_completion(configs, output, [])


def test_audit_rejects_changed_completion_even_with_success_receipts():
    report = {
        "status": "completed",
        "cleanup_completed": True,
        "qualification": False,
        "prepared_plan": {"sha256": "frozen"},
        "completion": {"optimizer_steps": [1, 2, 3, 4]},
    }
    with pytest.raises(ValueError, match="artifacts changed"):
        artifacts.validate_terminal(report, {"sha256": "frozen"}, {"optimizer_steps": [1, 2, 3]})


def test_port_probe_allows_time_wait_but_rejects_a_live_listener():
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(ValueError, match=f"Port {port} is unavailable"):
            verify_ports([port])
        with socket.create_connection(("127.0.0.1", port)) as client:
            connection, _ = listener.accept()
            connection.shutdown(socket.SHUT_WR)
            assert client.recv(1) == b""
        connection.close()
    with socket.socket() as bare_probe:
        with pytest.raises(OSError):
            bare_probe.bind(("127.0.0.1", port))
    verify_ports([port])


@pytest.mark.parametrize("trainer_exit", [0, 2])
def test_shared_supervisor_with_real_cpu_shim_processes(tmp_path, monkeypatch, trainer_exit):
    sockets = []
    for _ in range(5):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sockets.append(sock)
    ports = [sock.getsockname()[1] for sock in sockets]
    for sock in sockets:
        sock.close()
    shim = tmp_path / "roles.py"
    shim.write_text("""import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
role, port, exit_code = sys.argv[1:]
if role.startswith("policy-"):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = json.dumps({"data": [{"id": "/fixture/model"}]}).encode()
            self.send_response(201)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        def log_message(self, *args): pass
    HTTPServer(("127.0.0.1", int(port)), Handler).serve_forever()
elif role == "orchestrator":
    print("Orchestrator step loop done in 1s", flush=True)
    print("Orchestrator finished.", flush=True)
else:
    print("trainer fixture completed", flush=True)
    raise SystemExit(int(exit_code))
""")
    configs = {}
    for index, role in enumerate(("policy-0", "policy-1", "trainer", "orchestrator")):
        path = tmp_path / f"{role}.toml"
        path.write_text("# CPU process fixture\n")
        configs[role] = {
            "path": path,
            "derived_pin": resume.pin(path),
            "config": SimpleNamespace(
                server=SimpleNamespace(port=ports[index % 2]),
                data_parallel_rpc_port=ports[2 + index % 2],
                weight_broadcast=SimpleNamespace(port=ports[4]),
            ),
        }
    original_launch = lifecycle.launch_args

    def launch_shim(*arguments):
        role = Path(arguments[-1]).stem
        port = configs[role]["config"].server.port
        return original_launch(str(shim), role, str(port), str(trainer_exit))

    monkeypatch.setattr(lifecycle, "launch_args", launch_shim)
    request = {
        "source_label": "cpu-process-fixture",
        "source_revision": "fixture",
        "observer_revision": "fixture",
        "launch_id": "fixture",
        "parent_model": "/fixture/model",
        "timeout_seconds": 30,
    }
    output = tmp_path / "operator"

    def execute():
        return supervise(
            request=request,
            configs=configs,
            environments={role: lifecycle.cpu_environment(__import__("os").environ) for role in configs},
            native_root=tmp_path,
            output=output,
            schema="cpu-process-test",
            prepared_plan={"fixture": True},
            runtime_packages={},
            completion=lambda *args: {"cpu_shims": True},
            validate_inputs=lambda: None,
            final_inputs=lambda: {"immutable_inputs_verified": True},
        )

    if trainer_exit:
        with pytest.raises(ValueError, match="trainer exited unexpectedly"):
            execute()
    else:
        result = execute()
        assert result["status"] == "completed"
        assert result["completion"] == {"cpu_shims": True}
        assert result["qualification"] is False
    report = json.loads((output / "result.json").read_text())
    assert report["cleanup_completed"] is True
    assert all(
        row["readiness"]["health_status"] == 201 for row in report["processes"] if row["role"].startswith("policy-")
    )
    assert all(row["owned_processes_stopped"] for row in report["processes"])
    assert report["status"] == ("failed" if trainer_exit else "completed")


@pytest.fixture(params=[False, True])
def audit_provenance(tmp_path, monkeypatch, request):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    output = tmp_path / "output/operator"
    output.mkdir(parents=True)
    plan = {"schema": resume.SCHEMA if request.param else async_run.SCHEMA, "simulation": True}
    source_request = {
        "simulation": True,
        "runtime": {"packages": {"torch": "cpu", "vllm": None}},
        "source_revision": "frozen",
        "launch_id": "attempt",
    }
    launch = {
        "host": "compute-node",
        "simulation": True,
        "scheduler_environment": {"SLURM_JOB_ID": "42", "SLURM_STEP_ID": "0", "SLURM_JOB_NODELIST": "compute-node"},
    }
    report = {
        "status": "completed",
        "cleanup_completed": True,
        "simulation": True,
        "execution_receipt": {"pinned": True},
        "runtime_packages": source_request["runtime"]["packages"],
        "execution_context": {
            "observed_hostname": launch["host"],
            "scheduler_environment": launch["scheduler_environment"],
        },
        "processes": [
            {"role": role, "readiness": {"observed_hostname": launch["host"]}} for role in ("policy-0", "policy-1")
        ],
        "logs": {},
        "source_revision": "frozen",
        "launch_id": "attempt",
    }
    for role in inputs.ROLES:
        path = output / f"{role}.log"
        path.write_text("fixture\n")
        report["logs"][role] = resume.pin(path)
    (prepared / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "launch.json").write_text(json.dumps(launch))
    monkeypatch.setattr(async_run, "unchanged", lambda _: (source_request, None, None, {}))
    monkeypatch.setattr(resume, "unchanged", lambda *a, **kw: (source_request, None))
    monkeypatch.setattr(inputs, "verify_runtime", lambda _: None)
    monkeypatch.setattr(resume, "derive_configs", lambda _: (None, {}))
    monkeypatch.setattr(async_run, "verify_launch", lambda *a, **kw: {"pinned": True})
    for owner in (resume, artifacts):
        monkeypatch.setattr(owner, "collect_completion", lambda *a: {"optimizer_steps": [3, 4]})
    monkeypatch.setattr(artifacts, "validate_terminal", lambda *a: [])
    return prepared, source_request, report, output / "result.json"


def test_cold_audit_binds_observations_to_launch_not_current_host(audit_provenance, monkeypatch):
    prepared, _, report, result_path = audit_provenance
    monkeypatch.setattr(socket, "gethostname", lambda: "different-auditor-host")
    result_path.write_text(json.dumps(report))
    audited = async_run.audit_frozen(prepared)
    assert audited["status"] == "matched" and audited["simulation"] is True


@pytest.mark.parametrize("field", ["simulation", "packages", "host", "scheduler", "readiness", "request_simulation"])
def test_audit_rejects_relabelled_simulation_runtime_or_execution_host(audit_provenance, field):
    prepared, request, report, result_path = audit_provenance
    if field == "simulation":
        report["simulation"] = False
    elif field == "packages":
        report["runtime_packages"] = {"torch": "gpu", "vllm": "fake"}
    elif field == "host":
        report["execution_context"]["observed_hostname"] = "login-vm"
    elif field == "scheduler":
        report["execution_context"]["scheduler_environment"] = {"SLURM_JOB_ID": "99"}
    elif field == "readiness":
        report["processes"][1]["readiness"]["observed_hostname"] = "login-vm"
    else:
        request["simulation"] = False
    result_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="identity differs|packages changed|host differs|environment differs"):
        async_run.audit_frozen(prepared)
