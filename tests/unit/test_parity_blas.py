"""CPU state/receipt contracts for the explicit two-role BLAS diagnostic."""

import copy
import os
from types import SimpleNamespace

import pytest
import torch

from prime_rl.utils import parity_blas as blas
from prime_rl.utils.parity_capture import digest
from prime_rl.utils.shared_fa2_parity import validate_state as validate_shared


@pytest.fixture
def preference(monkeypatch):
    monkeypatch.setattr(torch.cuda.tunable, "is_enabled", lambda: False)
    state = {"enum": torch._C._BlasBackend.Cublaslt, "sets": []}

    def selected(value=None):
        if value is not None:
            state["sets"].append(value)
            state["enum"] = torch._C._BlasBackend.Cublas if value == "cublas" else value
        return state["enum"]

    return state, selected


def plan():
    return {
        blas.OPTION: "cublas",
        blas.LINEAR_OPTION: "torch",
        "runtime": {
            "trainer": {"effective_config": {blas.OPTION: "cublas"}},
            "sampler": {
                "effective_config": {
                    blas.OPTION: "cublas",
                    blas.LINEAR_OPTION: "torch",
                    "diagnostic_linear_environment": {"before": None, "selected": "0"},
                    "native_inference_config": {
                        "shared_fa2_diagnostic": {"provider_sha256": "a" * 64, "interface_sha256": "b" * 64}
                    },
                }
            },
        },
    }


def test_process_preference_survives_all_three_sampler_loads(preference):
    state, selected = preference
    session = blas.ProcessBlasPreference(role="sampler", rank=0, preference=selected)
    observations = []
    for generation, phase in enumerate(("fixed", "reloaded", "rollout"), 1):
        load = {"rank": 0, "pid": os.getpid(), "generation": generation, "phase": phase}
        observed = session.observe(load)
        blas.validate_state(observed, role="sampler", rank=0, load=load)
        observations.append(observed)
    assert state["sets"] == ["cublas"]
    assert state["enum"] == torch._C._BlasBackend.Cublas
    assert [row["load"]["phase"] for row in observations] == ["fixed", "reloaded", "rollout"]
    assert all(row["pid"] == os.getpid() for row in observations)


@pytest.mark.parametrize("mutation", ["actual", "rank", "pid", "load", "source"])
def test_drift_or_foreign_receipts_fail_closed(preference, mutation):
    state, selected = preference
    session = blas.ProcessBlasPreference(role="sampler", rank=0, preference=selected)
    load = {"pid": os.getpid(), "phase": "fixed"}
    if mutation == "actual":
        state["enum"] = torch._C._BlasBackend.Cublaslt
    observed = session.observe(load)
    if mutation == "rank":
        observed["rank"] = 1
    elif mutation == "pid":
        observed["pid"] += 1
    elif mutation == "load":
        observed["load"]["phase"] = "reloaded"
    elif mutation == "source":
        observed["source"]["source_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="BLAS"):
        blas.validate_state(observed, role="sampler", rank=0, load=load)


def test_nonbaseline_activation_and_cross_process_reuse_are_rejected(preference, monkeypatch):
    state, selected = preference
    state["enum"] = torch._C._BlasBackend.Cublas
    with pytest.raises(ValueError, match="baseline"):
        blas.ProcessBlasPreference(role="trainer", rank=0, preference=selected)
    assert state["sets"] == []
    state["enum"] = torch._C._BlasBackend.Cublaslt
    session = blas.ProcessBlasPreference(role="trainer", rank=0, preference=selected)
    monkeypatch.setattr(blas.os, "getpid", lambda: session.pid + 1)
    with pytest.raises(ValueError, match="owner process"):
        session.observe({})


@pytest.mark.parametrize("mutation", ["missing_role", "missing_top_level", "missing_shared_fa2", "unsupported"])
def test_opt_in_requires_both_roles_and_shared_provider(mutation):
    selected = plan()
    assert blas.requested_preference(selected) == "cublas"
    if mutation == "missing_role":
        del selected["runtime"]["trainer"]["effective_config"][blas.OPTION]
    elif mutation == "missing_top_level":
        del selected[blas.OPTION]
    elif mutation == "missing_shared_fa2":
        selected["runtime"]["sampler"]["effective_config"]["native_inference_config"] = {}
    else:
        selected[blas.OPTION] = "hipblas"
    with pytest.raises(ValueError, match="BLAS"):
        blas.requested_preference(selected)
    assert blas.requested_preference({}) is None


def test_trainer_retains_rejected_getter_before_failing(preference, monkeypatch):
    state, selected = preference
    monkeypatch.setattr(torch.backends.cuda, "preferred_blas_library", selected)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 3)
    records = []
    journal = SimpleNamespace(
        plan=plan(),
        phase="rollout",
        engine="trainer-3",
        pid=os.getpid(),
        active=None,
        ack={"receipt": "load-ack", "payload": {"checkpoint": "checkpoint-B"}},
        emit=lambda event, payload: records.append((event, copy.deepcopy(payload))),
    )
    blas.observe_trainer(journal, "activated", activate=True)
    for event in ("forward_start", "forward_end", "optimizer_start", "optimizer_complete"):
        journal.active = {"receipt": "forward-ack"} if event.startswith("forward") else None
        blas.observe_trainer(journal, event)
    assert state["sets"] == ["cublas"]
    assert len(records) == 5
    assert all(row[1]["state"]["rank"] == 3 and row[1]["state"]["load"]["phase"] == "rollout" for row in records)
    state["enum"] = torch._C._BlasBackend.Cublaslt
    with pytest.raises(ValueError, match="changed"):
        blas.observe_trainer(journal, "forward_start")
    assert records[-1][1]["state"]["actual"] == str(torch._C._BlasBackend.Cublaslt)


def test_shared_provider_consumer_requires_actual_matching_blas_receipt(preference):
    _, selected = preference
    session = blas.ProcessBlasPreference(role="sampler", rank=0, preference=selected)
    options = {"provider_sha256": "a" * 64, "interface_sha256": "b" * 64}
    load = {"rank": 0, "pid": os.getpid(), "checkpoint": "B", "generation": 3, "phase": "rollout"}
    state = {
        "enabled": True,
        "receipt": {
            **{key: load[key] for key in ("rank", "checkpoint", "generation", "phase")},
            "load_state_sha256": digest(load),
            "layers": 1,
            "provider": {
                "compiled_provider": {"sha256": "a" * 64},
                "interface": {"sha256": "b" * 64},
                "use_triton_rocm": False,
            },
        },
        "calls": {"0": {"dense": 1, "varlen": 31, "tokens": 1134}},
        "blas_preference": session.observe(load),
    }
    state["linear_controls"] = linear_controls()
    state["receipt"]["linear_controls"] = copy.deepcopy(state["linear_controls"])
    assert validate_shared([state], [load], options, blas_preference="cublas") == state
    with pytest.raises(ValueError, match="Unrequested"):
        validate_shared([state], [load], options)
    del state["blas_preference"]
    with pytest.raises(ValueError, match="Missing"):
        validate_shared([state], [load], options, blas_preference="cublas")


def linear_controls():
    return {
        "selectors": {
            "skinny_enabled": False,
            "batch_invariant": False,
            "tgemm_enabled": None,
            "triton_gemm_enabled": None,
            "dispatch": {"qualname": "rocm_unquantized_gemm", "source_sha256": blas.ROCM_LINEAR_UTILS_SHA256},
            "implementation": {
                "qualname": "rocm_unquantized_gemm_impl",
                "source_sha256": blas.ROCM_LINEAR_UTILS_SHA256,
            },
        },
        "aiter_enabled": None,
        "aiter_linear_enabled": None,
        "aiter_source": {"source_sha256": blas.AITER_SHA256},
        "head_apply": {"qualname": "UnquantizedEmbeddingMethod.apply", "source_sha256": blas.HEAD_APPLY_SHA256},
        "q_apply": {"qualname": "UnquantizedLinearMethod.apply", "source_sha256": blas.LINEAR_APPLY_SHA256},
        "checked_projection_modules": 7,
        "head_fp32_enabled": True,
        "head_logits": {
            "module": "prime_rl.inference.patches",
            "qualname": "monkey_patch_fp32_lm_head.<locals>._patched_get_logits",
        },
    }


def test_tunableop_and_environment_drift_rejected(preference, monkeypatch):
    state, selected = preference
    monkeypatch.setattr(torch.cuda.tunable, "is_enabled", lambda: True)
    with pytest.raises(ValueError, match="TunableOp disabled"):
        blas.ProcessBlasPreference(role="sampler", rank=0, preference=selected)
    assert state["sets"] == []
    monkeypatch.setattr(torch.cuda.tunable, "is_enabled", lambda: False)
    session = blas.ProcessBlasPreference(role="sampler", rank=0, preference=selected)
    load = {"pid": os.getpid()}
    monkeypatch.setenv("PYTORCH_TUNABLEOP_FILENAME", "changed-tuning-file")
    with pytest.raises(ValueError, match="environment changed"):
        blas.validate_state(session.observe(load), role="sampler", rank=0, load=load)
    monkeypatch.delenv("PYTORCH_TUNABLEOP_FILENAME")
    monkeypatch.setattr(torch.cuda.tunable, "is_enabled", lambda: True)
    with pytest.raises(ValueError, match="TunableOp"):
        blas.validate_state(session.observe(load), role="sampler", rank=0, load=load)


@pytest.mark.parametrize(
    "bypass", ["skinny_enabled", "tgemm_enabled", "triton_gemm_enabled", "aiter_enabled", "aiter_linear_enabled"]
)
def test_active_sampler_bypass_rejected(bypass):
    controls = linear_controls()
    blas.validate_sampler_linear_controls(controls)
    target = controls["selectors"] if bypass in controls["selectors"] else controls
    target[bypass] = True
    with pytest.raises(ValueError, match="bypass is active"):
        blas.validate_sampler_linear_controls(controls)


def test_sampler_environment_changes_only_explicit_child_flag():
    selected = plan()
    parent = {"PYTHONPATH": "/source:/corrected-fa2:/inherited", "PRIVATE_OTHER": "preserved"}
    assert blas.diagnostic_environment(selected, "trainer", parent) == parent
    child = blas.diagnostic_environment(selected, "sampler", parent)
    assert child == {**parent, blas.SKINNY_ENV: "0"}
    assert blas.SKINNY_ENV not in parent
    with pytest.raises(ValueError, match="Inherited"):
        blas.diagnostic_environment(selected, "sampler", {**parent, blas.SKINNY_ENV: "1"})


def test_trainer_rank_and_missing_activation_rejected(preference, monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    journal = SimpleNamespace(plan=plan(), engine="trainer-0", pid=os.getpid())
    with pytest.raises(ValueError, match="rank/PID"):
        blas.observe_trainer(journal, "forward_start")
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    with pytest.raises(ValueError, match="not activated before forward_start"):
        blas.observe_trainer(journal, "forward_start")
