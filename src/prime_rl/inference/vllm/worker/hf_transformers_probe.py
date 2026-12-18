"""Named worker RPCs for the synthetic Transformers-backend diagnostic."""

from pathlib import Path

from prime_rl.inference.hf_transformers_ops import inspect_hf_qwen3_modules
from prime_rl.inference.vllm.worker.filesystem import FileSystemWeightUpdateWorker
from prime_rl.utils.hidden_observer import HiddenObserver


class HFTransformersProbeWorker(FileSystemWeightUpdateWorker):
    def inspect_preserved_hf_operations(self, capture_root):
        from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear

        model = self.model_runner.model
        layers = model.text_config.num_hidden_layers
        classes = inspect_hf_qwen3_modules(model.model, layers)
        assert model._prime_preserved_hf_qwen3_modules == classes
        expected = {
            "self_attn.q_proj": ColumnParallelLinear,
            "self_attn.k_proj": ColumnParallelLinear,
            "self_attn.v_proj": ColumnParallelLinear,
            "self_attn.o_proj": RowParallelLinear,
            "mlp.gate_proj": ColumnParallelLinear,
            "mlp.up_proj": ColumnParallelLinear,
            "mlp.down_proj": RowParallelLinear,
        }
        linears = {}
        for index in range(layers):
            for suffix, cls in expected.items():
                name = f"layers.{index}.{suffix}"
                module = model.model.get_submodule(name)
                assert type(module) is cls, (name, type(module), cls)
                linears[name] = {"class": type(module).__name__, "weight_shape": list(module.weight.shape)}
        self._prime_transformers_probe_observer = HiddenObserver(
            model,
            Path(capture_root) / f"rank-{self.rank}",
            {"rank": self.rank, "scope": "tiny backend probe"},
            sampler=True,
        )
        return {"rank": self.rank, "hf_modules": classes, "parallel_linears": linears}

    def close_hf_probe_observer(self):
        self._prime_transformers_probe_observer.close()
        return {"rank": self.rank, "closed": True}
