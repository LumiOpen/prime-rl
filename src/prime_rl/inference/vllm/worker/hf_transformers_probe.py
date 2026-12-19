"""Named worker RPCs for the synthetic Transformers-backend diagnostic."""

import hashlib
import inspect
import os
from pathlib import Path

import torch

from prime_rl.inference.hf_transformers_ops import inspect_hf_qwen3_modules
from prime_rl.inference.vllm.worker.filesystem import FileSystemWeightUpdateWorker
from prime_rl.utils.hidden_observer import HiddenObserver


class HFTransformersProbeWorker(FileSystemWeightUpdateWorker):
    def inspect_preserved_hf_operations(self, capture_root):
        from vllm.model_executor.layers.attention import Attention
        from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear

        model = self.model_runner.model
        dtype = self.vllm_config.model_config.dtype
        precision = {
            "model_dtype": str(dtype),
            "torch_matmul_precision": torch.get_float32_matmul_precision(),
            "triton_f32_default": os.environ.get("TRITON_F32_DEFAULT"),
            "kv_cache_dtype": self.vllm_config.cache_config.cache_dtype,
            "parameter_dtypes": sorted({str(value.dtype) for value in model.parameters()}),
            "floating_buffer_dtypes": {
                name: str(value.dtype) for name, value in model.named_buffers() if value.is_floating_point()
            },
        }
        if dtype == torch.float32:
            assert precision["parameter_dtypes"] == ["torch.float32"]
            assert all(value == "torch.float32" for value in precision["floating_buffer_dtypes"].values())
            assert precision["torch_matmul_precision"] == "highest" and precision["triton_f32_default"] == "ieee"
            import triton.backends.amd.compiler
            import triton.language.core

            precision["triton_sources"] = {
                name: hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest()
                for name, module in (
                    ("amd.compiler", triton.backends.amd.compiler),
                    ("language.core", triton.language.core),
                )
            }
        layers = model.text_config.num_hidden_layers
        classes = inspect_hf_qwen3_modules(model.model, layers)
        assert model._prime_preserved_hf_qwen3_modules == classes
        cfg = model.text_config
        tp = self.vllm_config.parallel_config.tensor_parallel_size
        heads, kv_heads = cfg.num_attention_heads // tp, cfg.num_key_value_heads // tp
        expected = {
            "self_attn.q_proj": ColumnParallelLinear,
            "self_attn.k_proj": ColumnParallelLinear,
            "self_attn.v_proj": ColumnParallelLinear,
            "self_attn.o_proj": RowParallelLinear,
            "mlp.gate_proj": ColumnParallelLinear,
            "mlp.up_proj": ColumnParallelLinear,
            "mlp.down_proj": RowParallelLinear,
        }
        shapes = {
            "self_attn.q_proj": (heads * cfg.head_dim, cfg.hidden_size),
            "self_attn.k_proj": (kv_heads * cfg.head_dim, cfg.hidden_size),
            "self_attn.v_proj": (kv_heads * cfg.head_dim, cfg.hidden_size),
            "self_attn.o_proj": (cfg.hidden_size, heads * cfg.head_dim),
            "mlp.gate_proj": (cfg.intermediate_size // tp, cfg.hidden_size),
            "mlp.up_proj": (cfg.intermediate_size // tp, cfg.hidden_size),
            "mlp.down_proj": (cfg.hidden_size, cfg.intermediate_size // tp),
        }
        linears = {}
        attention = {}
        assert set(model.attention_instances) == set(range(layers))
        for index in range(layers):
            assert model.model.layers[index].self_attn.config._attn_implementation == "vllm"
            paged = model.attention_instances[index]
            assert type(paged) is Attention
            assert self.vllm_config.compilation_config.static_forward_context[f"{index}.attn"] is paged
            assert paged.num_heads == heads and paged.num_kv_heads == kv_heads
            attention[index] = {
                "class": type(paged).__name__,
                "implementation": type(paged.impl).__module__ + "." + type(paged.impl).__qualname__,
                "num_heads": paged.num_heads,
                "num_kv_heads": paged.num_kv_heads,
            }
            for suffix, cls in expected.items():
                name = f"layers.{index}.{suffix}"
                module = model.model.get_submodule(name)
                assert type(module) is cls, (name, type(module), cls)
                assert module.tp_size == tp and module.return_bias is False
                assert tuple(module.weight.shape) == shapes[suffix], (name, module.weight.shape, shapes[suffix])
                if cls is ColumnParallelLinear:
                    assert module.gather_output is False
                else:
                    assert module.input_is_parallel is True and module.reduce_results is True
                linears[name] = {"class": type(module).__name__, "weight_shape": list(module.weight.shape)}
        self._prime_transformers_probe_observer = HiddenObserver(
            model,
            Path(capture_root) / f"rank-{self.rank}",
            {"rank": self.rank, "scope": "tiny backend probe"},
            sampler=True,
        )
        return {
            "rank": self.rank,
            "hf_modules": classes,
            "parallel_linears": linears,
            "vllm_attention": attention,
            "precision": precision,
            "rms_norm_eps": cfg.rms_norm_eps,
        }

    def close_hf_probe_observer(self):
        self._prime_transformers_probe_observer.close()
        return {"rank": self.rank, "closed": True}
