"""Explicit process-lifetime BLAS preference for the shared-FA2 parity diagnostic."""

import copy
import os

import torch

from prime_rl.utils.parity_capture import digest, require

OPTION = "diagnostic_blas_preference"


def validate_option(value):
    require(value is None or value == "cublas", "Diagnostic BLAS preference must be absent or cublas")
    return value


def requested_preference(plan):
    requested = validate_option(plan.get(OPTION))
    if requested is None:
        require(
            all(
                plan.get("runtime", {}).get(role, {}).get("effective_config", {}).get(OPTION) is None
                for role in ("trainer", "sampler")
            ),
            "Diagnostic BLAS preference must match both native roles",
        )
        return None
    require(
        all(plan["runtime"][role]["effective_config"].get(OPTION) == requested for role in ("trainer", "sampler")),
        "Diagnostic BLAS preference must match both native roles",
    )
    inference = plan["runtime"]["sampler"]["effective_config"]["native_inference_config"]
    require(inference.get("shared_fa2_diagnostic") is not None, "Diagnostic BLAS preference requires shared FA2")
    return requested


class ProcessBlasPreference:
    def __init__(self, *, role, rank, preference=None):
        require(role in ("trainer", "sampler") and type(rank) is int and rank >= 0, "Invalid BLAS process owner")
        self.role, self.rank, self.pid = role, rank, os.getpid()
        self.preference = preference or torch.backends.cuda.preferred_blas_library
        before = self.preference()
        require(
            before == torch._C._BlasBackend.Cublaslt,
            "Diagnostic BLAS activation requires the observed Cublaslt baseline",
        )
        self.before = str(before)
        self.preference("cublas")
        require(self.preference() == torch._C._BlasBackend.Cublas, "Diagnostic BLAS preference did not activate")

    def observe(self, load):
        from prime_rl.utils.attention_observer import source_pin

        require(os.getpid() == self.pid, "Diagnostic BLAS owner process changed")
        return {
            "role": self.role,
            "rank": self.rank,
            "pid": self.pid,
            "load": copy.deepcopy(load),
            "requested": "cublas",
            "before_activation": self.before,
            "actual": str(self.preference()),
            "source": source_pin(ProcessBlasPreference),
            "scope": "Owned diagnostic process, including trainer backward and zero-LR optimizer; no restoration claim.",
        }


def validate_state(state, *, role, rank, load):
    from prime_rl.utils.attention_observer import source_pin

    require(
        state["role"] == role
        and state["rank"] == rank
        and type(state["pid"]) is int
        and state["pid"] > 0
        and state["load"] == load
        and state["requested"] == "cublas"
        and state["before_activation"] == str(torch._C._BlasBackend.Cublaslt)
        and state["actual"] == str(torch._C._BlasBackend.Cublas)
        and state["source"] == source_pin(ProcessBlasPreference),
        "Diagnostic BLAS preference, source or load owner changed",
    )
    if role == "sampler":
        require(state["pid"] == load["pid"], "Diagnostic BLAS sampler PID differs from its load")


def observe_trainer(journal, event, *, activate=False):
    if journal is None or requested_preference(journal.plan) is None:
        return
    rank = int(journal.engine.removeprefix("trainer-"))
    if activate:
        require(not hasattr(journal, "_blas_preference"), "Diagnostic trainer BLAS preference already active")
        journal._blas_preference = ProcessBlasPreference(role="trainer", rank=rank)
    session = journal._blas_preference
    load = {
        "plan": digest(journal.plan),
        "phase": journal.phase,
        "checkpoint": journal.ack["payload"]["checkpoint"],
        "loaded_receipt": journal.ack["receipt"],
        "engine": journal.engine,
    }
    state = session.observe(load)
    journal.emit(
        "blas_preference_" + event,
        {"state": state, "forward_start_receipt": journal.active["receipt"] if journal.active else None},
    )
    validate_state(state, role="trainer", rank=rank, load=load)
