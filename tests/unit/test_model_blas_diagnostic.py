"""State-machine checks; CPU fixtures provide no native GPU qualification."""

import copy

import pytest
import torch

from prime_rl.utils.model_blas_diagnostic import PreferenceSession


@pytest.fixture
def controls():
    saved = torch._C._BlasBackend.Cublaslt
    state = {"enum": saved, "other": True, "setters": []}

    def preference(value=None):
        if value is not None:
            state["setters"].append(value)
            state["enum"] = torch._C._BlasBackend.Cublas if value == "cublas" else value
        return state["enum"]

    def selectors():
        return {"linear_runtime": {"preferred_blas_backend": str(state["enum"])}, "other": state["other"]}

    return state, preference, selectors


@pytest.mark.parametrize("arm", ["native", "prefer_hipblas", "restored"])
def test_one_forward_restores_actual_getter_object(controls, arm):
    state, preference, selectors = controls
    session = PreferenceSession({"request": "one"}, arm, selectors, preference=preference)
    session.enter()
    session.forward_start()
    session.forward_end(True)
    record = session.finish({"request": "one"})
    assert record["restored"] and record["after"] == record["before"]
    assert record["forwards"][0]["completed"]
    assert state["setters"][-1] is session.saved
    assert record["during"]["linear_runtime"]["preferred_blas_backend"] == str(
        torch._C._BlasBackend.Cublas if arm == "prefer_hipblas" else session.saved
    )


def test_setter_partial_mutation_and_interrupt_restore(controls):
    state, preference, selectors = controls

    def interrupted(value=None):
        result = preference(value)
        if value == "cublas":
            raise KeyboardInterrupt("setter interrupted after mutation")
        return result

    session = PreferenceSession({"request": "one"}, "prefer_hipblas", selectors, preference=interrupted)
    with pytest.raises(KeyboardInterrupt):
        session.enter()
    assert state["enum"] is session.saved
    assert session.record["restored"] and session.record["errors"]


def test_unsupported_noop_setter_fails_and_restores(controls):
    _state, preference, selectors = controls

    def noop(value=None):
        return preference() if value == "cublas" else preference(value)

    session = PreferenceSession({"request": "one"}, "prefer_hipblas", selectors, preference=noop)
    with pytest.raises(ValueError, match="Controls changed"):
        session.enter()
    assert session.record["restored"]


def test_mismatched_owner_cannot_restore_another_request(controls):
    state, preference, selectors = controls
    session = PreferenceSession({"request": "one"}, "prefer_hipblas", selectors, preference=preference)
    session.enter()
    before = copy.deepcopy(state)
    with pytest.raises(ValueError, match="owner differs"):
        session.finish({"request": "two"})
    assert state == before
    session.restore({"request": "one"})


@pytest.mark.parametrize("failure", ["missing_forward", "incomplete_forward", "multiple_forwards", "flag_drift"])
def test_invalid_forward_or_controls_do_not_complete(controls, failure):
    state, preference, selectors = controls
    owner = {"request": "one"}
    session = PreferenceSession(owner, "prefer_hipblas", selectors, preference=preference)
    session.enter()
    if failure != "missing_forward":
        session.forward_start()
    if failure == "incomplete_forward":
        with pytest.raises(ValueError, match="did not return"):
            session.forward_end(False)
    if failure == "multiple_forwards":
        with pytest.raises(ValueError, match="exactly one"):
            session.forward_start()
    if failure == "flag_drift":
        state["other"] = False
    with pytest.raises(ValueError):
        session.finish(owner)
    assert state["enum"] is session.saved
    assert session.record["restored"] is (failure != "flag_drift")


def test_restore_failure_retains_active_preference_and_error(controls):
    state, preference, selectors = controls
    fail_restore = False

    def setter(value=None):
        if fail_restore and value is torch._C._BlasBackend.Cublaslt:
            raise RuntimeError("restoration failed")
        return preference(value)

    owner = {"request": "one"}
    session = PreferenceSession(owner, "prefer_hipblas", selectors, preference=setter)
    session.enter()
    session.forward_start()
    session.forward_end(True)
    fail_restore = True
    with pytest.raises(RuntimeError, match="restoration failed"):
        session.finish(owner)
    assert not session.record["restored"] and session.record["errors"]
    assert state["enum"] is torch._C._BlasBackend.Cublas
    fail_restore = False
    session.restore(owner)


def test_getter_failure_after_activation_attempts_exact_restore(controls):
    state, preference, selectors = controls
    calls = 0

    def observed():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("getter failed")
        return selectors()

    session = PreferenceSession({"request": "one"}, "prefer_hipblas", observed, preference=preference)
    with pytest.raises(RuntimeError, match="getter failed"):
        session.enter()
    assert state["enum"] is session.saved and session.record["restored"]


@pytest.fixture
def worker(controls, tmp_path, monkeypatch):
    import functools
    import importlib.util
    import os
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    from prime_rl.utils import parity_capture

    name = "prime_rl.inference.vllm.worker.shared_fa2_parity"
    monkeypatch.setitem(sys.modules, name, SimpleNamespace(SharedFA2ParityWorker=object))
    path = Path(parity_capture.__file__).parents[1] / "inference/vllm/worker/model_blas_diagnostic.py"
    spec = importlib.util.spec_from_file_location("model_blas_worker_cpu_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    state, preference, selectors = controls
    monkeypatch.setattr(module, "PreferenceSession", functools.partial(PreferenceSession, preference=preference))
    model = torch.nn.Linear(2, 2)
    value = module.ModelBlasDiagnosticWorker()
    value.rank, value.device = 0, "cpu"
    value.model_runner = SimpleNamespace(model=model)
    plan = {"phases": {"reloaded": {"probes": [{"case_id": "prefer_hipblas.one"}]}}}
    load = {"generation": 1, "phase": "reloaded", "rank": 0, "pid": os.getpid()}
    owner = {
        "plan": parity_capture.digest(plan),
        "case_id": "prefer_hipblas.one",
        "arm": "prefer_hipblas",
        "load": load,
        "request_receipt": "receipt",
    }
    value._prime_hidden_observer = SimpleNamespace(
        context={"forward_start_receipt": "receipt", "case_id": owner["case_id"]}
    )
    monkeypatch.setattr(module, "settings", lambda: (plan, "reloaded"))
    monkeypatch.setattr(module, "worker_state", lambda worker: copy.deepcopy(load))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setenv("PRIME_RL_PARITY_OUTPUT", str(tmp_path))
    value._blas_selectors = selectors
    value.parity_shared_fa2_state = lambda: {"receipt": {}}
    return value, owner, state, tmp_path, load


def test_worker_per_forward_ownership_and_terminal_restore(worker):
    value, owner, state, output, _load = worker
    value.model_blas_begin(owner)
    with pytest.raises(ValueError, match="Overlapping"):
        value.model_blas_begin(owner)
    value.model_runner.model(torch.ones(1, 2))
    with pytest.raises(ValueError, match="terminal"):
        value.model_blas_end(owner, False)
    assert state["enum"] is torch._C._BlasBackend.Cublas
    different = {**owner, "request_receipt": "another"}
    with pytest.raises(ValueError, match="owner differs"):
        value.model_blas_end(different, True)
    ended = value.model_blas_end(owner, True)
    assert ended["restored"] and ended["forwards"][0]["completed"]
    assert value._blas_session is None
    assert not value.model_runner.model._forward_hooks and not value.model_runner.model._forward_pre_hooks
    assert (output / "blas/prefer_hipblas.one.json").is_file()


def test_worker_unsubmitted_cancel_and_no_reuse(worker):
    value, owner, state, _output, _load = worker
    value.model_blas_begin(owner)
    record = value.model_blas_cancel_unsubmitted(owner)
    assert record["restored"] and record["cancelled_before_submission"]
    assert state["enum"] is torch._C._BlasBackend.Cublaslt
    with pytest.raises(ValueError, match="already used"):
        value.model_blas_begin(owner)


def test_worker_hook_install_cleanup_failure_still_restores(worker, monkeypatch):
    value, owner, state, _output, _load = worker

    def fail_hook(*args, **kwargs):
        raise RuntimeError("hook install failed")

    def fail_cleanup():
        raise RuntimeError("hook cleanup failed")

    monkeypatch.setattr(value.model_runner.model, "register_forward_hook", fail_hook)
    monkeypatch.setattr(value, "_blas_remove_hooks", fail_cleanup)
    with pytest.raises(RuntimeError, match="hook cleanup failed"):
        value.model_blas_begin(owner)
    assert state["enum"] is torch._C._BlasBackend.Cublaslt
    assert value._blas_session.record["restored"]


def test_worker_changed_load_and_removed_hook_reject(worker):
    value, owner, _state, _output, load = worker
    value.model_blas_begin(owner)
    load["generation"] = 2
    with pytest.raises(ValueError, match="load changed"):
        value._blas_guard()
    load["generation"] = 1
    value._blas_hooks[0].remove()
    with pytest.raises(ValueError, match="ownership changed"):
        value._blas_guard()
    assert value.model_blas_cancel_unsubmitted(owner)["restored"]


def test_worker_records_inference_tensor_version_unavailability(worker):
    value, owner, _state, _output, _load = worker
    with torch.inference_mode():
        value.model_runner.model = torch.nn.Linear(2, 2)
        identity = value._blas_identity()
        assert all(row["inference_tensor"] and row["version"] is None for row in identity["parameters"].values())
        value.model_blas_begin(owner)
        value.model_runner.model(torch.ones(1, 2))
        assert value.model_blas_end(owner, True)["restored"]
