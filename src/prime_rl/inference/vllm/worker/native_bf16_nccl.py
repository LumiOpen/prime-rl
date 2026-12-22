"""Owned native BF16 controls over native NCCL transfer generations."""

import math
import os
import socket

import torch

from prime_rl.inference.vllm.worker.native_bf16 import NativeBF16Controls
from prime_rl.inference.vllm.worker.nccl import NCCLWeightBroadcastReceiver, NCCLWeightUpdateWorker
from prime_rl.inference.vllm.worker.weight_transfer import load_weights_checkpoint_layerwise
from prime_rl.utils.attention_observer import require
from prime_rl.utils.nccl_observation import parent_schema


class NativeBF16NCCLWorker(NativeBF16Controls, NCCLWeightUpdateWorker):
    """Keep numerical controls shared with the filesystem worker."""

    def init_broadcaster(self, *args, **kwargs):
        raise ValueError("Native NCCL initialization requires its owned consistency operation")

    def update_weights_from_path(self, *args, **kwargs):
        raise ValueError("Native NCCL receive requires its owned request-drained transfer")

    def request_consistent_init_broadcaster(self, request, owner):
        from prime_rl.utils.exact_weight_readback import weight_lock

        with weight_lock(self):
            state = self._native_load()
            require(
                state["owner"] == owner
                and state["generation"] == 0
                and not hasattr(self, "_nccl_binding")
                and self.device.index == 0
                and torch.cuda.device_count() == 1,
                "Native NCCL requires one isolated GPU at device zero and one fresh owned lifetime",
            )
            require(
                set(request)
                == {"host", "port", "rank_offset", "inference_world_size", "timeout", "quantize_in_weight_transfer"}
                and isinstance(request["host"], str)
                and request["host"]
                and type(request["port"]) is int
                and 1024 <= request["port"] <= 65535
                and type(request["rank_offset"]) is int
                and type(request["inference_world_size"]) is int
                and 0 <= request["rank_offset"] < request["inference_world_size"]
                and not isinstance(request["timeout"], bool)
                and math.isfinite(request["timeout"])
                and request["timeout"] > 0
                and request["quantize_in_weight_transfer"] is False,
                "Invalid owned NCCL initialization contract",
            )
            self._nccl_binding = {"complete": False}
            self._nccl_schema = parent_schema(self.model_runner.model_config.model)
            self.nccl_broadcast_receiver = NCCLWeightBroadcastReceiver(
                host=request["host"],
                port=request["port"],
                rank=request["rank_offset"] + 1,
                world_size=request["inference_world_size"] + 1,
                device=self.device,
                timeout=request["timeout"],
            )
            self._nccl_binding = {
                "engine_id": owner,
                "nccl_rank": request["rank_offset"] + 1,
                "rendezvous_host": request["host"],
                "rendezvous_port": request["port"],
                "inference_world_size": request["inference_world_size"],
                "timeout": request["timeout"],
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "complete": True,
            }
            return dict(self._nccl_binding)

    def _receive_transfer(self, stream_hasher):
        require(getattr(self, "_native_reloading", False), "NCCL receive must hold the native reload owner")
        iterator = self.nccl_broadcast_receiver.receive_state_dict(stream_hasher)
        model = getattr(self.model_runner.model, "runnable", self.model_runner.model)
        load_weights_checkpoint_layerwise(model, iterator, self.model_runner.model_config, self.vllm_config)
        try:
            next(iterator)
        except StopIteration:
            return stream_hasher.finish()
        raise ValueError("NCCL loader returned before exhausting the complete tensor stream")
