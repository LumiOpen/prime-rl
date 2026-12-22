"""Owned native BF16 controls over ordinary filesystem reload generations."""

import copy
import os

import torch

from prime_rl.inference.request_consistency import reload_worker, worker_consistency_state
from prime_rl.inference.shared_fa2 import SharedFA2Attention, shared_worker_controls
from prime_rl.inference.vllm.worker.filesystem import FileSystemWeightUpdateWorker
from prime_rl.utils.attention_observer import require, source_pin
from prime_rl.utils.exact_weight_readback import weight_lock
from prime_rl.utils.native_bf16 import GenerationOwner, NativeBF16Process, emit_native, json_value
from prime_rl.utils.nccl_observation import weight_source
from prime_rl.utils.parity_blas import sampler_linear_controls, validate_sampler_linear_controls
from prime_rl.utils.rl_observation import worker_state


class NativeBF16Controls:
    def _native_controls(self):
        config = self.vllm_config
        model = config.model_config
        mode = getattr(config.compilation_config.mode, "value", config.compilation_config.mode)
        require(
            self.rank == 0
            and config.parallel_config.tensor_parallel_size == 1
            and config.parallel_config.data_parallel_size == 1
            and config.parallel_config.pipeline_parallel_size == 1
            and model.enforce_eager is True
            and mode == 0
            and not model.logits_processors
            and not model.quantization
            and config.speculative_config is None
            and config.lora_config is None
            and config.kv_transfer_config is None
            and self.load_config.load_format in ("auto", "safetensors")
            and not (config.additional_config or {}).get("shared_fa2_diagnostic")
            and all(p.dtype == torch.bfloat16 for p in self.model_runner.model.parameters()),
            "Native BF16 actual worker runtime is unsupported",
        )
        return shared_worker_controls(
            self,
            {"rank": self.rank, "compilation_mode": mode, "enforce_eager": model.enforce_eager},
            option_name="native_bf16",
            options=self._native_process.options,
        )

    def _native_load(self):
        physical, observed = worker_consistency_state(self), worker_state(self)
        tracked = getattr(self, "_prime_physical_load", {"generation": 0, "complete": True})
        require(
            physical["rank"] == observed["rank"] == self.rank
            and tracked == {"generation": physical["generation"], "complete": True}
            and observed["pid"] == os.getpid()
            and physical["generation"] == observed["generation"]
            and weight_source(physical) == weight_source(observed, observed=True)
            and observed["receipt"],
            "Native BF16 physical and observed weight generation differ",
        )
        return {**physical, "pid": observed["pid"], "weight_receipt": observed["receipt"]}

    def _native_install(self):
        from flash_attn import flash_attn_func, flash_attn_varlen_func
        from vllm.v1.attention.backend import AttentionType
        from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

        self._native_process.verify_provider()
        model = self.model_runner.model
        controls = self._native_controls()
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
            "Native BF16 requires original Triton decoder instances on every layer",
        )
        linear = sampler_linear_controls(model)
        validate_sampler_linear_controls(linear)
        require(linear["checked_projection_modules"] == 7 * count, "Native BF16 projection coverage differs")
        self._native_model = model
        self._native_receipt = json_value(
            {
                "layers": count,
                "controls": controls,
                "model_config": model.text_config.to_dict(),
                "linear_controls": linear,
                "provider": self._native_process.provider,
                "dense": source_pin(flash_attn_func),
                "varlen": source_pin(flash_attn_varlen_func),
                "adapter": source_pin(SharedFA2Attention),
            }
        )
        self._native_adapter = SharedFA2Attention(instances, flash_attn_func, flash_attn_varlen_func)
        self._native_owner.activate(self._native_load())
        state = self._native_state()
        emit_native("native_bf16_sampler_loaded", state=state)
        return state

    def _native_state(self):
        load = self._native_load()
        self._native_owner.observe(load)
        receipt, adapter = self._native_receipt, self._native_adapter
        require(
            self.model_runner.model is self._native_model
            and json_value(self._native_model.text_config.to_dict()) == receipt["model_config"]
            and json_value(self._native_controls()) == receipt["controls"]
            and json_value(sampler_linear_controls(self._native_model)) == receipt["linear_controls"]
            and not adapter.closed
            and all(instance.forward is adapter.wrappers[index] for index, instance in adapter.instances.items()),
            "Native BF16 model, controls or wrapper ownership changed",
        )
        return json_value({"process": self._native_process.observe(load), "attention": receipt})

    def _native_poison(self, operation):
        self._native_owner.poison()
        self._request_consistency_state = {**self._request_consistency_state, "complete": False}
        self._prime_physical_load = {**getattr(self, "_prime_physical_load", {"generation": 0}), "complete": False}
        emit_native("native_bf16_sampler_failed", operation=operation, rank=self.rank)

    def native_bf16_initialize(self, owner):
        with weight_lock(self):
            require(not hasattr(self, "_native_owner"), "Native BF16 worker was already initialized")
            initial = self._native_load()
            require(initial["owner"] == owner and initial["generation"] == 0, "Native BF16 initial owner differs")
            self._native_owner = GenerationOwner(owner, self.rank, os.getpid())
            try:
                self._native_process = NativeBF16Process(
                    self.vllm_config.additional_config["native_bf16"], "sampler", self.rank
                )
                return self._native_install()
            except BaseException:
                self._native_poison("initialize")
                raise

    def request_consistent_update_weights(self, payload, owner):
        with weight_lock(self):
            try:
                state = self._native_state()
                self._native_owner.begin_reload(owner, payload["expected_generation"])
                self._native_adapter.close()
                emit_native(
                    "native_bf16_sampler_generation_closed",
                    state=state,
                    calls=copy.deepcopy(self._native_adapter.calls),
                )
                self._native_reloading = True
                loaded = reload_worker(self, payload, owner)
                self._native_install()
                return loaded
            except BaseException:
                self._native_poison("reload")
                raise
            finally:
                self._native_reloading = False

    def update_weights_from_path(self, weight_path, capture_phase=None, load_nonce=None):
        require(getattr(self, "_native_reloading", False), "Native BF16 requires an owned request-drained reload")
        require(capture_phase is None and load_nonce is None, "Native BF16 excludes parity loads")
        return super().update_weights_from_path(weight_path)

    def native_bf16_state(self):
        # Request start/end equality excludes attention counters, which advance during generation.
        return self._native_state()

    def native_bf16_close(self, owner, generation):
        with weight_lock(self):
            if self._native_owner.status == "closed":
                self._native_owner.close(owner, generation)
                return copy.deepcopy(self._native_closed)
            try:
                state = self._native_state()
                self._native_process.verify_provider()
                self._native_owner.close(owner, generation)
                self._native_adapter.close()
                receipt = emit_native(
                    "native_bf16_sampler_closed",
                    state=state,
                    calls=copy.deepcopy(self._native_adapter.calls),
                )
                self._native_closed = {
                    "owner": owner,
                    "generation": generation,
                    "rank": self.rank,
                    "pid": os.getpid(),
                    "state": state,
                    "receipt": receipt,
                }
                return copy.deepcopy(self._native_closed)
            except BaseException:
                self._native_poison("close")
                raise


class NativeBF16Worker(NativeBF16Controls, FileSystemWeightUpdateWorker):
    """Pinned BF16 controls over the ordinary filesystem worker."""
