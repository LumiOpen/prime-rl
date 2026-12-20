"""Shared FA2 intervention following ordinary journaled filesystem reloads."""

import copy

import torch

from prime_rl.inference.vllm.worker.filesystem import FileSystemWeightUpdateWorker
from prime_rl.utils.attention_observer import require, runtime_pin, source_pin
from prime_rl.utils.matched_attention_rpc import rpc_metadata
from prime_rl.utils.parity_capture import attention_layers, digest, settings, validate_worker_runtime, worker_state
from prime_rl.utils.shared_fa2_parity import diagnostic_options


class SharedFA2ParityWorker(FileSystemWeightUpdateWorker):
    def _shared_controls(self, plan):
        from prime_rl.inference.hf_transformers_ops import inspect_hf_qwen3_modules, validate_transformers_qwen3

        config, model = self.vllm_config, self.model_runner.model
        validate_transformers_qwen3(config)
        native = validate_worker_runtime(self, plan, require_eager=True)
        additional = config.additional_config or {}
        backend = config.attention_config.backend
        require(
            config.model_config.dtype == torch.bfloat16
            and config.model_config.logprobs_mode == "raw_logprobs"
            and config.parallel_config.tensor_parallel_size == 1
            and config.cache_config.cache_dtype in ("auto", "bfloat16")
            and config.cache_config.enable_prefix_caching is False
            and config.scheduler_config.enable_chunked_prefill is False
            and getattr(backend, "name", backend) == "TRITON_ATTN"
            and not config.attention_config.backend_per_kind
            and additional.get("preserve_hf_qwen3_ops") is True
            and additional.get("fp32_lm_head") is True
            and additional.get("shared_fa2_diagnostic") == diagnostic_options(plan),
            "Shared FA2 requires the reviewed native BF16/HF/head/cache/attention controls",
        )
        modules = inspect_hf_qwen3_modules(model.model, model.text_config.num_hidden_layers)
        require(modules == model._prime_preserved_hf_qwen3_modules, "Shared FA2 preserved HF inventory differs")
        processor = model.logits_processor
        head = source_pin(processor._get_logits)
        require(
            getattr(processor, "_fp32_lm_head_enabled", False) is True
            and head["module"] == "prime_rl.inference.patches"
            and head["qualname"] == "monkey_patch_fp32_lm_head.<locals>._patched_get_logits",
            "Shared FA2 requires the existing native FP32 output-head path",
        )
        return {"native": native, "hf_modules": modules, "fp32_head": head, "additional_config": additional}

    def _update_weights_from_path(self, weight_path, capture_phase=None, load_nonce=None):
        from flash_attn import flash_attn_func, flash_attn_varlen_func
        from vllm.v1.attention.backend import AttentionType
        from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

        from prime_rl.inference.shared_fa2 import SharedFA2Attention, compiled_provider_receipt

        selected = settings()
        require(selected is not None, "Shared FA2 requires a parity plan")
        plan, _ = selected
        options = diagnostic_options(plan)
        require(options is not None and not attention_layers(plan), "Shared FA2 excludes attention operand observers")
        require(capture_phase in plan["phases"] and load_nonce is not None, "Shared FA2 requires a journaled load")
        previous = getattr(self, "_shared_fa2", None)
        if previous is not None:
            self.parity_shared_fa2_state()
            previous.close()
            del self._shared_fa2
        loaded = super()._update_weights_from_path(weight_path, capture_phase, load_nonce)
        require(loaded is not None, "Shared FA2 requires an acknowledged native load")
        from prime_rl.utils.parity_blas import ProcessBlasPreference, requested_preference, validate_state

        if requested_preference(plan) is not None:
            if not hasattr(self, "_parity_blas_preference"):
                self._parity_blas_preference = ProcessBlasPreference(role="sampler", rank=self.rank)
            validate_state(self._parity_blas_preference.observe(loaded), role="sampler", rank=self.rank, load=loaded)
        provider = compiled_provider_receipt(options["provider_sha256"], options["interface_sha256"])
        model = self.model_runner.model
        controls = self._shared_controls(plan)
        count = model.text_config.num_hidden_layers
        instances = {index: layer.impl for index, layer in model.attention_instances.items()}
        require(
            set(instances) == set(range(count))
            and all(
                type(impl) is TritonAttentionImpl
                and impl.attn_type == AttentionType.DECODER
                and getattr(impl.forward, "__func__", None) is TritonAttentionImpl.forward
                for impl in instances.values()
            ),
            "Shared FA2 requires original Triton decoder instances on every layer",
        )
        self._shared_fa2_model = model
        self._shared_fa2_plan = plan
        self._shared_fa2_receipt = copy.deepcopy(
            {
                "kind": "prime_rl_shared_fa2_diagnostic",
                "rank": self.rank,
                "checkpoint": loaded["checkpoint"],
                "phase": loaded["phase"],
                "generation": loaded["generation"],
                "load_state_sha256": digest(loaded),
                "layers": count,
                "controls": controls,
                "model_config": model.text_config.to_dict(),
                "runtime": runtime_pin(),
                "dense": source_pin(flash_attn_func),
                "varlen": source_pin(flash_attn_varlen_func),
                "provider": provider,
                "adapter": source_pin(SharedFA2Attention),
                "scope": "All-layer BF16 FA2 diagnostic; no numerical qualification or serving-performance claim.",
            }
        )
        self._shared_fa2 = SharedFA2Attention(instances, flash_attn_func, flash_attn_varlen_func)
        if requested_preference(plan) is not None:
            from prime_rl.utils.parity_blas import sampler_linear_controls, validate_sampler_linear_controls

            self._shared_fa2_receipt["linear_controls"] = sampler_linear_controls(model)
            validate_sampler_linear_controls(self._shared_fa2_receipt["linear_controls"])
        return loaded

    @rpc_metadata
    def parity_shared_fa2_state(self):
        require(hasattr(self, "_shared_fa2"), "Shared FA2 is not installed after an acknowledged load")
        receipt, adapter = self._shared_fa2_receipt, self._shared_fa2
        require(
            self.model_runner.model is self._shared_fa2_model
            and self._shared_fa2_model.text_config.to_dict() == receipt["model_config"]
            and digest(worker_state(self)) == receipt["load_state_sha256"]
            and self._shared_controls(self._shared_fa2_plan) == receipt["controls"],
            "Shared FA2 native load, model or controls changed",
        )
        require(
            not adapter.closed
            and all(instance.forward is adapter.wrappers[index] for index, instance in adapter.instances.items()),
            "Shared FA2 all-layer wrapper ownership changed",
        )
        state = {"enabled": True, "receipt": receipt, "calls": adapter.calls}
        preference = getattr(self, "_parity_blas_preference", None)
        if preference is not None:
            from prime_rl.utils.parity_blas import sampler_linear_controls

            state["blas_preference"] = preference.observe(worker_state(self))
            state["linear_controls"] = sampler_linear_controls(self.model_runner.model)
        return copy.deepcopy(state)
