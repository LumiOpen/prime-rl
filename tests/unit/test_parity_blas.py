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
def preference():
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
        "runtime": {
            "trainer": {"effective_config": {blas.OPTION: "cublas"}},
            "sampler": {
                "effective_config": {
                    blas.OPTION: "cublas",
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
    records = []
    journal = SimpleNamespace(
        plan=plan(),
        phase="rollout",
        engine="trainer-3",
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
    assert validate_shared([state], [load], options, blas_preference="cublas") == state
    with pytest.raises(ValueError, match="Unrequested"):
        validate_shared([state], [load], options)
    del state["blas_preference"]
    with pytest.raises(ValueError, match="Missing"):
        validate_shared([state], [load], options, blas_preference="cublas")
