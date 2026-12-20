"""Explicit, serial, same-load full-model BLAS preference diagnostic RPCs."""

import copy
import os
from pathlib import Path

import torch

from prime_rl.inference.vllm.worker.shared_fa2_parity import SharedFA2ParityWorker
from prime_rl.utils.attention_observer import runtime_pin, source_pin
from prime_rl.utils.linear_operand_probe import native_terminal_context, write
from prime_rl.utils.matched_attention_rpc import rpc_metadata
from prime_rl.utils.model_blas_diagnostic import ARMS, PreferenceSession
from prime_rl.utils.parity_capture import digest, require, settings, worker_invalidate_capture, worker_state


class ModelBlasDiagnosticWorker(SharedFA2ParityWorker):
    def _blas_selectors(self):
        return native_terminal_context()[1]

    def _blas_identity(self):
        model = self.model_runner.model
        return {
            "model": id(model),
            "parameters": {
                name: {
                    "pointer": value.data_ptr(),
                    "version": None if torch.is_inference(value) else value._version,
                    "inference_tensor": torch.is_inference(value),
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                    "stride": list(value.stride()),
                }
                for name, value in model.named_parameters()
            },
        }

    def _blas_persist(self):
        session = self._blas_session
        directory = Path(os.environ["PRIME_RL_PARITY_OUTPUT"]) / "blas"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (session.owner["case_id"] + ".json")
        # The latest state belongs to this new request; prior captures are never opened.
        temporary = path.with_suffix(".pending")
        write(temporary, session.record)
        temporary.replace(path)

    def _blas_guard(self):
        session = self._blas_session
        require(worker_state(self) == session.owner["load"], "BLAS request load changed")
        require(self._blas_identity() == self._blas_parameters, "Resident model parameters changed")
        require(
            all(mapping.get(handle.id) is callback for mapping, handle, callback in self._blas_callbacks),
            "BLAS forward observer ownership changed",
        )
        self.parity_shared_fa2_state()
        return session.check()

    @rpc_metadata
    def model_blas_runtime(self):
        require(getattr(self, "_blas_session", None) is None, "BLAS request remains active")
        return {
            "rank": self.rank,
            "pid": os.getpid(),
            "load": worker_state(self),
            "runtime": runtime_pin(),
            "worker": source_pin(ModelBlasDiagnosticWorker),
            "session": source_pin(PreferenceSession),
            "selectors": self._blas_selectors(),
            "model_parameters": self._blas_identity(),
            "shared_fa2": self.parity_shared_fa2_state()["receipt"],
        }

    @rpc_metadata
    def model_blas_begin(self, owner):
        require(getattr(self, "_blas_session", None) is None, "Overlapping BLAS request owner")
        require(set(owner) == {"plan", "case_id", "arm", "load", "request_receipt"}, "BLAS owner fields differ")
        plan, _ = settings()
        cases = {row["case_id"] for row in plan["phases"]["reloaded"]["probes"]}
        require(
            owner["plan"] == digest(plan)
            and owner["case_id"] in cases
            and owner["arm"] in ARMS
            and owner["case_id"].startswith(owner["arm"] + ".")
            and owner["load"] == worker_state(self)
            and owner["load"]["rank"] == self.rank
            and owner["load"]["pid"] == os.getpid()
            and owner["load"]["generation"] == 1
            and owner["load"]["phase"] == "reloaded",
            "BLAS owner differs from acknowledged B request",
        )
        hidden = self._prime_hidden_observer
        require(
            hidden.context is not None
            and hidden.context["forward_start_receipt"] == owner["request_receipt"]
            and hidden.context["case_id"] == owner["case_id"],
            "BLAS owner differs from the bound native forward context",
        )
        seen = getattr(self, "_blas_seen", set())
        require(owner["case_id"] not in seen, "BLAS request identity was already used")
        seen.add(owner["case_id"])
        self._blas_seen = seen
        torch.cuda.synchronize(self.device)
        self._blas_parameters = self._blas_identity()
        session = self._blas_session = PreferenceSession(owner, owner["arm"], self._blas_selectors)
        self._blas_hooks = []
        self._blas_callbacks = []
        try:
            session.enter()
            self._blas_guard()

            def before(module, args):
                try:
                    self._blas_guard()
                    session.forward_start()
                except BaseException as error:
                    session.fail(error)
                    raise
                finally:
                    self._blas_persist()

            def after(module, args, output):
                try:
                    self._blas_guard()
                    session.forward_end(output is not None)
                except BaseException as error:
                    session.fail(error)
                    raise
                finally:
                    self._blas_persist()

            model = self.model_runner.model
            before_handle = model.register_forward_pre_hook(before)
            self._blas_hooks.append(before_handle)
            self._blas_callbacks.append((model._forward_pre_hooks, before_handle, before))
            after_handle = model.register_forward_hook(after, always_call=True)
            self._blas_hooks.append(after_handle)
            self._blas_callbacks.append((model._forward_hooks, after_handle, after))
        except BaseException as error:
            session.fail(error)
            try:
                self._blas_remove_hooks()
            finally:
                session.restore(owner)
            raise
        finally:
            self._blas_persist()
        return copy.deepcopy(session.record)

    def _blas_remove_hooks(self):
        for handle in self._blas_hooks:
            handle.remove()
        self._blas_hooks = []

    @rpc_metadata
    def model_blas_cancel_unsubmitted(self, owner):
        session = self._blas_session
        require(session is not None, "No active BLAS request")
        session.check_owner(owner)
        require(not session.record["forwards"], "Cannot cancel a BLAS request after model execution")
        try:
            session.record["cancelled_before_submission"] = True
            return session.restore(owner)
        finally:
            self._blas_remove_hooks()
            self._blas_persist()
            if session.record["restored"]:
                self._blas_session = None

    @rpc_metadata
    def model_blas_end(self, owner, terminal):
        session = self._blas_session
        require(session is not None, "No active BLAS request")
        session.check_owner(owner)
        require(terminal is True, "Require confirmed native terminal output before ending BLAS request")
        try:
            torch.cuda.synchronize(self.device)
            self._blas_guard()
            return session.finish(owner)
        except BaseException as error:
            session.fail(error)
            raise
        finally:
            try:
                session.restore(owner)
            finally:
                self._blas_remove_hooks()
                self._blas_persist()
                if session.record["restored"]:
                    self._blas_session = None

    @rpc_metadata
    def model_blas_close(self):
        require(getattr(self, "_blas_session", None) is None, "Cannot close with an active or unconfirmed request")
        self.parity_shared_fa2_state()
        load = worker_state(self)
        state = self.model_blas_runtime()
        worker_invalidate_capture(self)
        closed = self._shared_fa2.close()
        return {"load": load, "runtime": state, "closed": closed, "requests": sorted(self._blas_seen)}
