"""Real file hashing across resumed-launch boundaries; no model work or GPU claims."""

import json
import shutil
import sys
from pathlib import Path

import pytest

from prime_rl.utils import async_checkpoint_resume as resume
from prime_rl.utils import async_checkpoint_supervisor as supervisor
from prime_rl.utils import async_run
from prime_rl.utils import async_run_inputs as inputs
from tests.unit.utils.test_async_run import FIXTURES, bindings, recipe  # noqa: F401


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def sealed_file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    path.chmod(0o444)
    path.parent.chmod(0o555)


def public_run(prepared):
    return resume._run_verified(prepared, runtime_verifier=inputs.verify_runtime)


@pytest.fixture
def runtime_attempt(bindings, tmp_path, monkeypatch):  # noqa: F811
    python = tmp_path / "python"
    python.write_bytes(b"test Python binary")
    uv = tmp_path / "uv"
    uv.write_bytes(b"test uv binary")
    monkeypatch.setattr(sys, "executable", str(python))
    monkeypatch.setattr(inputs.shutil, "which", lambda name: str(uv) if name == "uv" else None)
    versions = {name: "test-version" for name in inputs.PACKAGES}
    monkeypatch.setattr(resume.lifecycle, "package_version", versions.get)
    # Native import/source ownership is independently exercised by the CLI campaign.
    monkeypatch.setattr(resume, "verify_native", lambda request: {"fixture": "native-source"})
    paths = [tmp_path / "image.sif", tmp_path / "overlay.squashfs"]
    for index, path in enumerate(paths):
        path.write_bytes(bytes([index]) * (2048 + index))
    search = tmp_path / "search"
    search.mkdir(mode=0o555)
    runtime = {
        "python": str(python),
        "python_file": resume.pin(python),
        "pythonpath": [str(search)],
        "uv": {"path": str(uv), "pin": resume.pin(uv)},
        "files": {str(path): resume.pin(path) for path in paths},
        "packages": dict(versions),
    }
    assets = {}
    for name in bindings["paths"].values():
        root = Path(name)
        sealed_file(root / "input", b"parent or data")
        assets[name] = {"input": resume.pin(root / "input")}
    namespace = tmp_path / "attempt"
    prepared = namespace / "prepared"
    (prepared / "load-receipts").mkdir(parents=True)
    original = tmp_path / "original/trainer"
    progress = tmp_path / "original/orchestrator/progress.pt"
    sealed_file(original / "checkpoint.distcp", b"checkpoint")
    sealed_file(progress, b"progress")
    _, copied, output = resume.checkpoint_paths(namespace)
    sealed_file(copied / "checkpoint.distcp", b"checkpoint")
    sealed_file(output / "checkpoints/step_2/orchestrator/progress.pt", b"progress")
    _, configs = inputs.derive_configs(FIXTURES, recipe(), bindings, tmp_path / "prior")
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    baseline_configs = {}
    for role, config in configs.items():
        path = baseline / f"{role}.toml"
        resume.write_config(path, config)
        baseline_configs[role] = {"path": str(path), "pin": resume.pin(path)}
    request = {
        "schema": resume.SCHEMA,
        "source_label": "instrumented-stock-499",
        "source_revision": "fixture",
        "observer_revision": "fixture",
        "launch_id": "fresh",
        "namespace": str(namespace),
        "runtime": runtime,
        "parent_model": bindings["paths"]["POLICY_MODEL"],
        "assets": assets,
        "baseline_configs": baseline_configs,
        "timeout_seconds": 30,
        "observation_timeout_seconds": 10,
        "role_environment": {
            role: ({key: "-1" for key in inputs.DEVICE_KEYS} if role == "orchestrator" else {}) for role in resume.ROLES
        },
        "original_checkpoint": {
            "trainer": str(original),
            "trainer_files": {"checkpoint.distcp": resume.pin(original / "checkpoint.distcp")},
            "orchestrator": str(progress),
            "orchestrator_pin": resume.pin(progress),
        },
    }
    _, derived = resume.derive_configs(request)
    for role, config in derived.items():
        resume.write_config(prepared / f"{role}.toml", config)
    write_json(prepared / "request.json", request)
    write_json(prepared / "load-plan.json", {"fixture": True})
    identity = namespace / "runtime/identity.json"
    write_json(identity, {"python_file": runtime["python_file"]})
    plan = {
        "files": {path.name: resume.pin(path) for path in prepared.iterdir() if path.is_file()},
        "runtime_receipt": resume.pin(identity),
        "original": resume.verify_original(request),
    }
    write_json(prepared / "plan.json", plan)
    counted = []
    original_pin = resume.pin

    def counting_pin(path):
        value = original_pin(path)
        if str(path) in runtime["files"]:
            counted.append((str(path), value["bytes"]))
        return value

    monkeypatch.setattr(resume, "pin", counting_pin)
    monkeypatch.setattr(inputs, "pin", counting_pin)
    yield dict(prepared=prepared, request=request, runtime=runtime, versions=versions, counted=counted)
    for path in sorted(tmp_path.rglob("*"), reverse=True):
        if path.is_dir():
            path.chmod(0o755)


def test_resumed_launch_hashes_runtime_once_and_reuses_actual_packages(runtime_attempt, monkeypatch):
    value = runtime_attempt

    def observe_launch(**arguments):
        assert arguments["runtime_packages"] == value["versions"]
        assert len(value["counted"]) == 2
        assert sum(size for _, size in value["counted"]) == 4097
        arguments["validate_inputs"]()
        assert len(value["counted"]) == 4  # Existing terminal verification still hashes all runtime files.
        arguments["final_inputs"]()
        return {"fixture": "no native roles launched"}

    monkeypatch.setattr(supervisor, "supervise", observe_launch)
    public_run(value["prepared"])
    value["counted"].clear()
    public_run(value["prepared"])  # A separate invocation performs a new complete entry check.


def test_public_unchanged_contract_and_independent_audit_checks_remain(runtime_attempt):
    value = runtime_attempt
    request, plan = resume.unchanged(value["prepared"], pristine=True)
    assert request == value["request"] and plan["original"]
    assert len(value["counted"]) == 2
    # audit_frozen retains both its unchanged check and complete public-runtime check.
    resume.unchanged(value["prepared"], pristine=False)
    inputs.verify_runtime(request["runtime"])
    assert len(value["counted"]) == 6


@pytest.mark.parametrize("boundary", ["entry", "terminal", "audit", "new_invocation"])
def test_runtime_mutation_is_rejected_at_each_retained_boundary(runtime_attempt, monkeypatch, boundary):
    value = runtime_attempt
    prepared, runtime = value["prepared"], value["runtime"]
    callbacks = {}
    monkeypatch.setattr(supervisor, "supervise", lambda **arguments: callbacks.update(arguments))
    if boundary != "entry":
        public_run(prepared)
    image = Path(next(iter(runtime["files"])))
    image.write_bytes(b"changed" * 500)
    action = {
        "entry": lambda: public_run(prepared),
        "terminal": lambda: callbacks["validate_inputs"](),
        "audit": lambda: resume.unchanged(prepared, pristine=False),
        "new_invocation": lambda: public_run(prepared),
    }[boundary]
    with pytest.raises(ValueError, match="Runtime input changed"):
        action()


@pytest.mark.parametrize("fault", ["python_bytes", "python_path", "uv_bytes", "uv_path", "searchpath", "packages"])
def test_complete_entry_and_audit_runtime_checks_reject_drift(runtime_attempt, monkeypatch, fault):
    value = runtime_attempt
    runtime = value["runtime"]
    if fault == "python_bytes":
        Path(runtime["python"]).write_bytes(b"changed Python")
    elif fault == "python_path":
        other = Path(runtime["python"]).with_name("other-python")
        shutil.copyfile(runtime["python"], other)
        monkeypatch.setattr(sys, "executable", str(other))
    elif fault == "uv_bytes":
        Path(runtime["uv"]["path"]).write_bytes(b"changed uv")
    elif fault == "uv_path":
        monkeypatch.setattr(inputs.shutil, "which", lambda name: "/different/uv")
    elif fault == "searchpath":
        Path(runtime["pythonpath"][0]).chmod(0o755)
    else:
        value["versions"]["torch"] = "changed-version"
    with pytest.raises(ValueError):
        public_run(value["prepared"])
    with pytest.raises(ValueError):
        inputs.verify_runtime(runtime)


def test_public_dispatch_leaves_complete_entry_verification_to_resume(tmp_path, monkeypatch):
    prepared = tmp_path / "prepared"
    write_json(prepared / "plan.json", {"schema": resume.SCHEMA})
    monkeypatch.setattr(sys, "argv", ["async_run", "_run", "--prepared", str(prepared)])
    monkeypatch.setattr(async_run, "verify_launch", lambda path: {"launch": "checked"})
    seen = []
    result = {"status": "completed", "qualification": False, "simulation": True, "cleanup_completed": True}
    monkeypatch.setattr(resume, "_run_verified", lambda path, **kwargs: seen.append((path, kwargs)) or result)
    monkeypatch.setattr(inputs, "verify_runtime", lambda runtime: pytest.fail("Redundant wrapper runtime check"))
    async_run.main()
    assert seen == [(prepared, {"runtime_verifier": inputs.verify_runtime, "execution_receipt": {"launch": "checked"}})]


def test_standalone_resume_preserves_narrow_runtime_schema(runtime_attempt, monkeypatch):
    value = runtime_attempt
    prepared = value["prepared"]
    request = value["request"]
    request["runtime"].pop("python_file")
    request["runtime"].pop("uv")
    write_json(prepared / "request.json", request)
    plan = json.loads((prepared / "plan.json").read_text())
    plan["files"]["request.json"] = resume.pin(prepared / "request.json")
    write_json(prepared / "plan.json", plan)
    observed = []
    monkeypatch.setattr(supervisor, "supervise", lambda **kwargs: observed.append(kwargs) or {"fixture": True})
    assert resume.run(prepared) == {"fixture": True}
    assert observed[0]["runtime_packages"] == value["versions"]
    assert len(value["counted"]) == 2
    observed[0]["validate_inputs"]()
    assert len(value["counted"]) == 4
