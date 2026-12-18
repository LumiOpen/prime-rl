"""Explicit fixed-forward diagnostic RPCs; ordinary workers do not use these."""

import json
import os
import socket
from pathlib import Path

from prime_rl.inference.vllm.worker.filesystem import FileSystemWeightUpdateWorker
from prime_rl.utils.attention_observer import AttentionObserver, require, runtime_pin, source_pin
from prime_rl.utils.attention_replay import tensor_record
from prime_rl.utils.hidden_observer import HiddenObserver
from prime_rl.utils.matched_attention_live import (
    LayerOneInputObserver,
    MatchedAttentionObserver,
    validate_request_context,
    validate_sampler_settings,
)
from prime_rl.utils.matched_attention_probe import load_trainer_reference
from prime_rl.utils.matched_attention_rpc import rpc_metadata
from prime_rl.utils.parity_capture import (
    digest,
    file_digest,
    validate_worker_runtime,
    verified_checkpoint,
    verify_tokenizer,
)
from prime_rl.utils.parity_smoke import write_json


class MatchedAttentionWorker(FileSystemWeightUpdateWorker):
    def _diagnostic_controls(self, plan):
        from prime_rl.inference.hf_transformers_ops import inspect_hf_qwen3_modules, validate_transformers_qwen3

        config, model = self.vllm_config, self.model_runner.model
        authored = plan["runtime"]["sampler"]["effective_config"]["native_inference_config"]
        settings = validate_sampler_settings(config, authored)
        validate_transformers_qwen3(config)
        modules = inspect_hf_qwen3_modules(model.model, 36)
        require(
            modules == getattr(model, "_prime_preserved_hf_qwen3_modules", None),
            "Preserved HF module inventory differs",
        )
        processor = model.logits_processor
        require(getattr(processor, "_fp32_lm_head_enabled", False) is True, "Actual output-head FP32 path is disabled")
        source = source_pin(processor._get_logits)
        require(
            source["module"] == "prime_rl.inference.patches"
            and source["qualname"] == "monkey_patch_fp32_lm_head.<locals>._patched_get_logits",
            "Actual output-head implementation differs",
        )
        return {"settings": settings, "hf_modules": modules, "fp32_head": source}

    def update_weights_from_path(self, weight_path, capture_phase=None, load_nonce=None):
        require(not hasattr(self, "_matched_loaded"), "Unjournaled reload during fixed diagnostic")
        return super().update_weights_from_path(weight_path, capture_phase, load_nonce)

    @rpc_metadata
    def diagnostic_load(self, plan_path, output_root, load_nonce):
        require(not os.environ.get("PRIME_RL_PARITY_PLAN"), "Fixed-only diagnostic cannot enable parity capture")
        require(not hasattr(self, "_matched_loaded"), "Diagnostic permits one load per worker lifetime")
        require(isinstance(load_nonce, str) and load_nonce.startswith("sha256:"), "Missing load nonce")
        plan = json.loads(Path(plan_path).read_text())
        require(
            plan["schema_version"] == 1
            and plan["kind"] == "prime_rl_matched_attention_plan"
            and set(plan["phases"]) == {"fixed"},
            "Unsupported fixed-only diagnostic plan",
        )
        require(plan["sampler_worker_ranks"] == [0] and self.rank == 0, "Diagnostic requires one TP1 sampler")
        native = validate_worker_runtime(self, plan, require_eager=True)
        require(native["tp_size"] == 1, "Diagnostic requires TP1")
        verify_tokenizer(plan, self.vllm_config.model_config.tokenizer)
        phase = plan["phases"]["fixed"]
        path = plan["checkpoints"][phase["checkpoint"]]["directory"]
        before = verified_checkpoint(plan, "fixed", path)
        result = super().update_weights_from_path(path)
        require(result is None, "Unexpected parity-enabled load")
        require(verified_checkpoint(plan, "fixed", path) == before, "Checkpoint changed during native load")
        model = self.model_runner.model
        require(not hasattr(model, "runnable"), "Diagnostic requires the uncompiled model")
        require(set(model.attention_instances) == set(range(36)), "Require all 36 Prelude layers")
        from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

        require(
            all(type(paged.impl) is TritonAttentionImpl for paged in model.attention_instances.values()),
            "Require native Triton on every layer",
        )
        methods = [
            (model.attention_instances[i].impl, model.attention_instances[i].impl.forward.__func__) for i in range(36)
        ]
        require(
            all(function is TritonAttentionImpl.forward for _, function in methods),
            "Unexpected initial attention wrapper",
        )
        cfg = model.text_config
        require(
            cfg.num_hidden_layers == 36
            and cfg.num_attention_heads == 32
            and cfg.num_key_value_heads == 8
            and cfg.head_dim == 128
            and cfg.rms_norm_eps == 1e-6,
            "Loaded model differs from Prelude attention scope",
        )
        root = Path(output_root) / f"sampler-{self.rank}"
        root.mkdir(parents=True, exist_ok=False)
        loaded = {
            "kind": "prime_rl_matched_attention_worker_loaded",
            "rank": self.rank,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "plan": digest(plan),
            "phase": "fixed",
            "checkpoint": before,
            "policy_version": phase["policy_version"],
            "generation": 1,
            "load_nonce": load_nonce,
            "load_completed": True,
            "native": native,
            "runtime": runtime_pin(),
            "diagnostic_controls": self._diagnostic_controls(plan),
            "model_class": type(model).__module__ + "." + type(model).__qualname__,
            "model_config": cfg.to_dict(),
            "simulation": plan["simulation"],
        }
        write_json(root / "loaded.json", loaded)
        self._matched_plan, self._matched_root, self._matched_loaded = plan, root, loaded
        self._matched_model = model
        self._matched_methods = methods
        self._matched_active, self._matched_seen = None, set()
        self._matched_hidden = self._matched_boundary = None
        return loaded

    @rpc_metadata
    def diagnostic_begin(self, context, arm, reference=None):
        require(hasattr(self, "_matched_loaded") and self._matched_active is None, "Worker is not loaded and idle")
        require(arm in ("native", "shadow", "matched"), "Unknown diagnostic arm")
        probe = validate_request_context(context, self._matched_loaded, self._matched_plan)
        require(context["request_id"] not in self._matched_seen, "Duplicate diagnostic request")
        require(context.get("arm", arm) == arm, "Conflicting request arm")
        require(runtime_pin() == self._matched_loaded["runtime"], "Worker runtime changed after load")
        require(
            self._diagnostic_controls(self._matched_plan) == self._matched_loaded["diagnostic_controls"],
            "Diagnostic sampler controls changed after load",
        )
        require(self.model_runner.model is self._matched_model, "Loaded sampler model was replaced")
        self._native_methods_unchanged()
        require(
            self.model_runner.model.text_config.to_dict() == self._matched_loaded["model_config"],
            "Loaded model configuration changed",
        )
        require(
            validate_worker_runtime(self, self._matched_plan, require_eager=True) == self._matched_loaded["native"],
            "Native worker configuration changed",
        )
        self._matched_seen.add(context["request_id"])
        context = json.loads(json.dumps(context, allow_nan=False))
        self._matched_active = {"context": context, "arm": arm, "probe": probe}
        try:
            model = self.model_runner.model
            hidden = HiddenObserver(
                model,
                self._matched_root / context["repeat_id"],
                self._matched_loaded,
                sampler=True,
                require_context=True,
            )
            self._matched_hidden = hidden
            if arm == "native":
                require(reference is None, "Native control cannot select a trainer replacement")
                hidden.attention_observer = AttentionObserver(model, hidden, [0, 1], sampler=True)
            else:
                require(
                    isinstance(reference, dict) and set(reference) == {"observation", "plan", "journal"},
                    "Missing fresh trainer reference",
                )
                trainer = load_trainer_reference(reference["observation"], reference["plan"], reference["journal"])
                require(trainer[0]["evidence"]["plan"] == context["plan"], "Trainer reference belongs to another plan")
                require(
                    trainer[0]["verified_case_id"] == context["case_id"], "Trainer reference belongs to another case"
                )
                hidden.attention_observer = MatchedAttentionObserver(
                    model, hidden, arm=arm, reference=trainer, context=context
                )
            self._matched_boundary = LayerOneInputObserver(model, hidden)
            hidden.set_context(context)
            return self._diagnostic_ack()
        except BaseException:
            self.diagnostic_close()
            raise

    def _diagnostic_ack(self):
        context = self._matched_active["context"]
        return {
            **{
                key: self._matched_loaded[key]
                for key in ("rank", "generation", "load_nonce", "checkpoint", "policy_version")
            },
            **{key: context[key] for key in ("request_id", "repeat_id", "forward_start_receipt", "cache_reset")},
            "context": context,
            "load_state_sha256": digest(self._matched_loaded),
            "load_record_sha256": file_digest(self._matched_root / "loaded.json"),
        }

    def _native_methods_unchanged(self):
        for index, (impl, function) in enumerate(self._matched_methods):
            current = self.model_runner.model.attention_instances[index].impl
            require(
                current is impl and current.forward.__self__ is impl and current.forward.__func__ is function,
                "Attention method changed outside owned wrapper",
            )

    @rpc_metadata
    def diagnostic_end(self, request_id):
        require(
            self._matched_active is not None and self._matched_active["context"]["request_id"] == request_id,
            "Wrong completed request",
        )
        hidden, boundary = self._matched_hidden, self._matched_boundary
        context = self._matched_active["context"]
        result = self._diagnostic_ack()
        try:
            require(self.model_runner.model is self._matched_model, "Loaded sampler model was replaced during request")
            require(runtime_pin() == self._matched_loaded["runtime"], "Worker runtime changed during request")
            require(
                self._diagnostic_controls(self._matched_plan) == self._matched_loaded["diagnostic_controls"],
                "Diagnostic sampler controls changed during request",
            )
            require(
                self._matched_model.text_config.to_dict() == self._matched_loaded["model_config"],
                "Model configuration changed during request",
            )
            require(
                validate_worker_runtime(self, self._matched_plan, require_eager=True) == self._matched_loaded["native"],
                "Native worker configuration changed during request",
            )
            require(hidden.sequence == 1 and hidden.active is None, "Require exactly one completed fixed forward")
            hidden_path = hidden.directory / "forward-000001.json"
            record, tensors = tensor_record(hidden_path)
            require(
                record["forward_completed"]
                and record["capture_error"] is None
                and record["forward_context"] == context,
                "Incomplete or unbound hidden forward",
            )
            require(
                tensors["input_ids"].reshape(-1).tolist() == self._matched_active["probe"]["prompt_token_ids"],
                "Worker forward tokens differ",
            )
            require(
                tensors["positions"].reshape(-1).tolist() == list(range(tensors["input_ids"].numel())),
                "Worker forward is not complete prefill",
            )
            require(boundary.record is not None, "Missing actual decoder-layer-one boundary")
            attention = hidden.attention_observer
            observations = sorted(attention.directory.glob("attention-*-layer-*.json"))
            expected_layers = [0, 1] if self._matched_active["arm"] == "native" else [1]
            require(
                sorted(tensor_record(path)[0]["layer"] for path in observations) == expected_layers,
                "Unexpected attention record population",
            )
            result.update(
                directory=str(hidden.directory),
                hidden_record=str(hidden_path),
                attention_records=[str(path) for path in observations],
                layer1_record=str(boundary.record),
                probe_record=str(attention.probe_record) if isinstance(attention, MatchedAttentionObserver) else None,
                callback_qualification={"qualified": False, "scope": "Native control; no replacement callback"},
            )
            if isinstance(attention, MatchedAttentionObserver):
                require(attention.probe_record is not None, "Missing completed layer-zero intervention")
                dispatch_path = attention.directory / "layer-zero-dispatch.json"
                dispatch = json.loads(dispatch_path.read_text())
                require(dispatch["forward_context"] == context, "Callback evidence belongs to another request")
                result["callback_qualification"] = {
                    "qualified": dispatch["callback_source_verified"] and dispatch["gpu_execution"],
                    "record": str(dispatch_path),
                    "sha256": file_digest(dispatch_path),
                    **dispatch,
                }
            hidden.clear_context(context["forward_start_receipt"])
        finally:
            self.diagnostic_close()
        self._native_methods_unchanged()
        result["wrapper_restored"] = True
        write_json(hidden.directory / "worker-completed.json", result)
        return result

    @rpc_metadata
    def diagnostic_close(self):
        if getattr(self, "_matched_boundary", None) is not None:
            self._matched_boundary.close()
            self._matched_boundary = None
        if getattr(self, "_matched_hidden", None) is not None:
            self._matched_hidden.close()
            self._matched_hidden = None
        self._matched_active = None
        self._native_methods_unchanged()
        return {"rank": self.rank, "generation": self._matched_loaded["generation"], "closed": True}
