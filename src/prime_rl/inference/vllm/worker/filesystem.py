from typing import TYPE_CHECKING

from torch.nn import Module
from vllm.model_executor.model_loader import DefaultModelLoader, get_model_loader

from prime_rl.inference.vllm.worker.weight_transfer import load_weights_checkpoint_layerwise
from prime_rl.utils.parity_capture import (
    worker_hidden_context,
    worker_invalidate_capture,
    worker_load_complete,
    worker_load_start,
    worker_state,
)
from prime_rl.utils.rl_observation import audit, observe_reload
from prime_rl.utils.rl_observation import worker_state as observed_worker_state

# This is to get type hints for the Worker class but not actually extend it at runtime as this is required by vLLM worker extension
if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

    Worker = Worker
else:
    Worker = object


class FileSystemWeightUpdateWorker(Worker):
    """vLLM worker extension for updating weights in-place using shared filesystem."""

    def init_broadcaster(self) -> None:
        """Initialize the broadcaster."""
        ...

    def liveness_probe(self) -> None:
        """No-op RPC used by the API server liveness endpoint."""
        return None

    def request_consistency_state(self) -> dict:
        from prime_rl.inference.request_consistency import worker_consistency_state

        return worker_consistency_state(self)

    def request_consistency_synchronize(self) -> None:
        import torch

        torch.cuda.synchronize(self.device)

    def request_consistency_bind(self, owner: str) -> dict:
        from prime_rl.inference.request_consistency import bind_worker

        return bind_worker(self, owner)

    def request_consistent_update_weights(self, payload: dict, owner: str) -> dict:
        from prime_rl.inference.request_consistency import reload_worker
        from prime_rl.utils.exact_weight_readback import weight_lock

        with weight_lock(self):
            return reload_worker(self, payload, owner)

    def request_consistency_exact_readback(
        self, expected: dict, scope: str, output_dir: str, artifact_kind: str
    ) -> dict:
        from prime_rl.inference.exact_weight_readback import readback_worker

        return readback_worker(self, expected, scope, output_dir, artifact_kind)

    def update_weights_from_path(
        self, weight_path: str, capture_phase: str | None = None, load_nonce: str | None = None
    ) -> dict | None:
        """Update weights from a specified path in shared filesystem containing a HF-compatible checkpoint."""
        from prime_rl.utils.exact_weight_readback import physical_reload

        with physical_reload(self):
            return self._update_weights_from_path(weight_path, capture_phase, load_nonce)

    def _update_weights_from_path(
        self, weight_path: str, capture_phase: str | None = None, load_nonce: str | None = None
    ) -> dict | None:
        worker_invalidate_capture(self)
        capture = worker_load_start(weight_path, capture_phase, load_nonce)
        # Get vLLM model runner and model
        # When enforce_eager=True, model isn't wrapped by torch.compile so no .runnable attr
        model_runner = self.model_runner
        if hasattr(model_runner.model, "runnable"):
            model = model_runner.model.runnable
        else:
            model = model_runner.model
        assert isinstance(model, Module)

        # Get vLLM model loader
        model_loader = get_model_loader(self.load_config)
        assert isinstance(model_loader, DefaultModelLoader)
        local_source = DefaultModelLoader.Source(
            weight_path,
            revision=None,  # TODO: Check that this is correct or if we should use the default (model_config.revision)
            prefix="",
            fall_back_to_pt=getattr(model, "fall_back_to_pt_during_load", True),
            allow_patterns_overrides=getattr(model, "allow_patterns_overrides", None),
        )
        weights_iterator = model_loader._get_weights_iterator(local_source)
        with observe_reload(self, weight_path, model):
            load_weights_checkpoint_layerwise(
                model,
                weights_iterator,
                self.model_runner.model_config,
                self.vllm_config,
            )
            if str(self.vllm_config.model_config.dtype) == "torch.float32" and (
                self.vllm_config.additional_config or {}
            ).get("preserve_hf_qwen3_ops", False):
                from prime_rl.inference.hf_transformers_ops import fp32_sampler_runtime
                from prime_rl.utils.logger import get_logger

                self._prime_fp32_runtime = fp32_sampler_runtime(self)
                get_logger().info(f"FP32 sampler after weight load: {self._prime_fp32_runtime}")
        return worker_load_complete(self, weight_path, capture)

    def rl_observation_state(self) -> dict | None:
        return audit(lambda: observed_worker_state(self))

    def parity_weight_state(self) -> dict:
        return worker_state(self)

    def parity_hidden_context(self, context: dict, clear: bool = False) -> dict:
        return worker_hidden_context(self, context, clear)
