import copy
import runpy
from pathlib import Path

import pytest
import torch


@pytest.fixture
def probe(monkeypatch):
    directory = Path(__file__).resolve().parents[2] / "scripts/parity_diagnostics"
    monkeypatch.syspath_prepend(str(directory))
    return runpy.run_path(str(directory / "replay_linear_blas.py"))


@pytest.mark.parametrize("change", [False, True])
@pytest.mark.parametrize("failure", [None, "operator", "activation"])
def test_backend_preference_restores_original_enum(probe, change, failure):
    original = torch._C._BlasBackend.Cublaslt
    state, setters = [original], []

    def preference(value=None):
        if value is not None:
            setters.append(value)
            state[0] = torch._C._BlasBackend.Cublas if value == "cublas" else value
            if failure == "activation" and value == "cublas":
                raise RuntimeError("activation failed after setting preference")
        return state[0]

    def execute():
        with probe["blas_preference_diagnostic"](change, preference=preference) as record:
            assert state[0] == (torch._C._BlasBackend.Cublas if change else original)
            if failure == "operator":
                raise RuntimeError("operator failed")
        assert record["restored"] and record["after"] == str(original)

    if failure == "operator" or (change and failure == "activation"):
        with pytest.raises(RuntimeError, match="failed"):
            execute()
    else:
        execute()
    assert state[0] is original and setters[-1] is original


def test_unsupported_preference_is_rejected_and_restored(probe):
    original = torch._C._BlasBackend.Cublaslt
    setters = []

    def preference(value=None):
        if value is not None:
            setters.append(value)
        return original

    with pytest.raises(ValueError, match="was not applied"):
        with probe["blas_preference_diagnostic"](True, preference=preference):
            raise AssertionError("Unsupported setter must not reach the operator")
    assert setters == ["cublas", original]


def test_failed_preference_restoration_is_not_completion(probe):
    state = [torch._C._BlasBackend.Cublaslt]

    def preference(value=None):
        if value == "cublas":
            state[0] = torch._C._BlasBackend.Cublas
        return state[0]

    with pytest.raises(ValueError, match="restoration failed"):
        with probe["blas_preference_diagnostic"](True, preference=preference):
            pass


@pytest.mark.parametrize("changed", [False, True])
def test_only_declared_backend_selector_may_change(probe, changed):
    baseline = {
        "linear_runtime": {
            "preferred_blas_backend": str(torch._C._BlasBackend.Cublaslt),
            "environment": {"TORCH_BLAS_PREFER_HIPBLASLT": None},
        },
        "bf16_reduced_precision_reduction": True,
    }
    actual = copy.deepcopy(baseline)
    if changed:
        actual["linear_runtime"]["preferred_blas_backend"] = str(torch._C._BlasBackend.Cublas)
    probe["require_diagnostic_selectors"](actual, baseline, change=changed)
    actual["bf16_reduced_precision_reduction"] = False
    with pytest.raises(ValueError, match="beyond the declared"):
        probe["require_diagnostic_selectors"](actual, baseline, change=changed)
