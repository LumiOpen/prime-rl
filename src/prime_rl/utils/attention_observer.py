"""Opt-in fixed-probe observations of actual post-RoPE operands and native output."""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import os
from functools import wraps
from pathlib import Path

import torch
from safetensors.torch import save

from prime_rl.utils.hidden_observer import _layout, _snapshot


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same_bytes(left, right):
    return (
        left.shape == right.shape
        and left.dtype == right.dtype
        and torch.equal(
            left.contiguous().reshape(-1).view(torch.uint8), right.contiguous().reshape(-1).view(torch.uint8)
        )
    )


def source_pin(function):
    path = Path(inspect.getsourcefile(inspect.unwrap(function)))
    return {
        "module": function.__module__,
        "qualname": function.__qualname__,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def layout(tensor):
    return {
        **_layout(tensor),
        "storage_offset": tensor.storage_offset(),
        "data_ptr_mod_256": tensor.data_ptr() % 256,
        "storage_ptr_mod_256": tensor.untyped_storage().data_ptr() % 256,
    }


ENVIRONMENT_KEYS = (
    "USE_HUB_KERNELS",
    "FLASH_ATTENTION_TRITON_AMD_ENABLE",
    "FLASH_ATTENTION_DETERMINISTIC",
    "VLLM_BATCH_INVARIANT",
    "VLLM_TRITON_USE_TD",
    "VLLM_ROCM_USE_SKINNY_GEMM",
    "VLLM_ROCM_USE_AITER",
    "VLLM_ROCM_USE_AITER_LINEAR",
    "TORCH_BLAS_PREFER_HIPBLASLT",
)
SOURCE_FILES = {
    "transformers": (
        "transformers/integrations/flash_attention.py",
        "transformers/modeling_flash_attention_utils.py",
        "transformers/models/qwen3/modeling_qwen3.py",
    ),
    "flash-attn": ("flash_attn/flash_attn_interface.py",),
    "vllm": (
        "vllm/v1/attention/backends/triton_attn.py",
        "vllm/v1/attention/ops/triton_unified_attention.py",
        "vllm/model_executor/layers/utils.py",
    ),
}


def runtime_pin():
    """Pin installed source without importing another engine into the trainer."""
    packages, sources = {}, {}
    for package, files in SOURCE_FILES.items():
        dist = importlib.metadata.distribution(package)
        packages[package] = dist.version
        for name in files:
            sources[name] = hashlib.sha256(Path(dist.locate_file(name)).read_bytes()).hexdigest()
    return {
        "packages": packages,
        "sources": sources,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "environment": {name: os.environ.get(name) for name in ENVIRONMENT_KEYS},
        "device_name": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "gcn_arch": getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "gcnArchName", None),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def compact_blocks(cache, block_table, sequence_lengths):
    """Retain complete referenced blocks, including tails and shared-prefix blocks."""
    require(
        cache.ndim == 4 and block_table.ndim == 2 and sequence_lengths.ndim == 1,
        "Require logical BHN2D cache, block table and sequence lengths",
    )
    require(cache.shape[2] > 0 and cache.shape[-1] % 2 == 0, "Invalid cache block/head dimension")
    require(len(sequence_lengths) == len(block_table) > 0, "Cache metadata batch mismatch")
    require(
        block_table.dtype in (torch.int32, torch.int64) and sequence_lengths.dtype in (torch.int32, torch.int64),
        "Cache indices must be integers",
    )
    block_size = cache.shape[2]
    original = block_table.detach().cpu()
    used, mapping = [], {}
    remapped = torch.zeros_like(original)
    for row, length in enumerate(sequence_lengths.detach().cpu().tolist()):
        require(length > 0, "Require positive actual context lengths")
        count = (length + block_size - 1) // block_size
        require(count <= original.shape[1], "Block table omits active context")
        for column, physical in enumerate(original[row, :count].tolist()):
            require(0 <= physical < len(cache), "Active block ID is outside cache")
            if physical not in mapping:
                mapping[physical] = len(used)
                used.append(physical)
            remapped[row, column] = mapping[physical]
    indices = torch.tensor(used, device=cache.device, dtype=torch.int64)
    return _snapshot(cache.index_select(0, indices)), remapped, used


def dense_cache(cache, block_table, sequence_lengths):
    """Gather K/V in logical sequence order, excluding unused tail slots."""
    compact, table, _ = compact_blocks(cache, block_table, sequence_lengths)
    half = compact.shape[-1] // 2
    keys, values, offsets = [], [], [0]
    for row, length in enumerate(sequence_lengths.detach().cpu().tolist()):
        count = (length + compact.shape[2] - 1) // compact.shape[2]
        slots = compact[table[row, :count].long()].transpose(1, 2).reshape(-1, compact.shape[1], 2 * half)[:length]
        keys.append(slots[..., :half])
        values.append(slots[..., half:])
        offsets.append(offsets[-1] + length)
    return torch.cat(keys).contiguous(), torch.cat(values).contiguous(), torch.tensor(offsets, dtype=torch.int32)


def validate_sampler_rows(tensors, size):
    """Bind a serial fixed request to chunk positions and the updated physical cache."""
    starts, lengths = tensors["query_start_loc"].tolist(), tensors["seq_lens"].tolist()
    require(
        starts == [0, size] and len(lengths) == 1 and lengths[0] >= size > 0,
        "Attention diagnosis requires one active request with exact query offsets",
    )
    positions = tensors["positions"].reshape(-1)
    require(
        positions.numel() >= size and tensors["input_ids"].numel() == positions.numel(), "Missing actual token rows"
    )
    expected = torch.arange(lengths[0] - size, lengths[0], dtype=positions.dtype)
    require(torch.equal(positions[:size], expected), "Query positions do not match cached-prefix/chunk lengths")
    cache, table = tensors["kv_cache"], tensors["block_table"]
    block_size = cache.shape[2]
    slots = table[0, expected.long() // block_size].long() * block_size + expected.long() % block_size
    require(
        torch.equal(tensors["slot_mapping"][:size].long(), slots), "Slot mapping does not bind current query to cache"
    )
    dense_k, dense_v, _ = dense_cache(cache, tensors["compact_block_table"], tensors["seq_lens"])
    require(
        torch.equal(dense_k[-size:], tensors["key"]) and torch.equal(dense_v[-size:], tensors["value"]),
        "Captured cache does not contain the current post-RoPE K/V rows",
    )


def trainer_dispatch(query, mask, kwargs):
    from transformers.modeling_flash_attention_utils import _is_packed_sequence, lazy_import_flash_attention

    (dense, varlen, _, _, _), _ = lazy_import_flash_attention("flash_attention_2")
    explicit = all(
        kwargs.get(name) is not None for name in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
    )
    packed = bool(_is_packed_sequence(kwargs.get("position_ids"), batch_size=query.shape[0]))
    mode = "padding" if mask is not None else "varlen" if explicit or packed else "dense"
    return {"mode": mode, "function": source_pin(dense if mode == "dense" else varlen)}


class AttentionObserver:
    """Reuse the native parity journal and HiddenObserver's exact forward context."""

    def __init__(self, model, hidden, layers, *, sampler=False):
        require(
            hidden.require_context and hidden.identity["phase"] == "fixed",
            "Attention capture requires fixed-phase journal context",
        )
        require(
            isinstance(layers, list)
            and layers
            and all(type(i) is int and i in (0, 1) for i in layers)
            and len(set(layers)) == len(layers),
            "Select distinct attention layers from [0, 1]",
        )
        self.hidden, self.sampler = hidden, sampler
        self.sequence, self.pending = 0, {}
        self.handles, self.restore = [], []
        self.modules = {id(model.model.layers[i].self_attn): i for i in layers}
        require(
            all(
                model.model.layers[i].self_attn.config._attn_implementation
                == ("vllm" if sampler else "flash_attention_2")
                for i in layers
            ),
            "Selected layers do not use the expected native attention interface",
        )
        self.observer_pin = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.runtime = runtime_pin()
        targets = []
        if sampler:
            for index in layers:
                paged = model.attention_instances[index]
                require(
                    type(paged.impl).__name__ == "TritonAttentionImpl", "Replay requires actual TritonAttentionImpl"
                )
                require(
                    paged.num_heads == model.text_config.num_attention_heads
                    and paged.num_kv_heads == model.text_config.num_key_value_heads,
                    "Attention diagnosis requires sampler TP1",
                )
                targets.append(
                    (paged.impl, "forward", paged.impl.forward, self._sampler_forward(index, paged.impl.forward))
                )
        else:
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

            original = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]
            targets.append((ALL_ATTENTION_FUNCTIONS, "flash_attention_2", original, self._trainer_forward(original)))
        self.directory = hidden.directory / "attention"
        self.directory.mkdir(exist_ok=False)
        try:
            for owner, name, original, replacement in targets:
                if name == "forward":
                    setattr(owner, name, replacement)
                else:
                    owner[name] = replacement
                self.restore.append((owner, name, original, replacement))
            for index in layers:
                self.handles.append(
                    model.model.layers[index].self_attn.register_forward_pre_hook(self._before, with_kwargs=True)
                )
        except Exception:
            self.close()
            raise

    def _before(self, module, args, kwargs):
        if self.hidden.active is None:
            return  # Activation-checkpoint recomputation is outside the observed forward.
        index = self.modules[id(module)]
        require(index not in self.pending, "Nested attention observation")
        value = kwargs.get("hidden_states", args[0] if args else None)
        require(self.hidden.active_context is not None, "Missing native forward-start receipt")
        self.pending[index] = {
            "projection_input": _snapshot(value),
            "projection_input_layout": layout(value),
            "projection_input_requires_grad": value.requires_grad,
        }

    def _base(self, index, original):
        require(
            index in self.pending and self.hidden.active_context is not None,
            "Attention has no matching model/linear input",
        )
        record = self.pending.pop(index)
        tensors = {
            "projection_input": record.pop("projection_input"),
            "input_ids": _snapshot(self.hidden.active["input_ids"]),
            "positions": _snapshot(self.hidden.active["positions"]),
        }
        event = {
            "schema_version": 1,
            "kind": "prime_rl_attention_operand_observation",
            "sampler": self.sampler,
            "layer": index,
            "identity": self.hidden.identity,
            "forward_context": self.hidden.active_context,
            "execution_context": self.hidden.execution_context,
            "hidden_forward_record": f"forward-{self.hidden.sequence + 1:06d}.json",
            "observer_sha256": self.observer_pin,
            "native_attention": source_pin(original),
            "runtime": self.runtime,
            **record,
        }
        return event, tensors

    def _write(self, event, tensors):
        self.sequence += 1
        stem = f"attention-{self.sequence:06d}-layer-{event['layer']}"
        raw = save(tensors)
        with (self.directory / (stem + ".safetensors")).open("xb") as stream:
            stream.write(raw)
        event.update(
            tensor_file=stem + ".safetensors",
            tensor_sha256=hashlib.sha256(raw).hexdigest(),
            attention_returned=True,
            completion_scope="Join original HiddenObserver record and native journal; attention return alone is not model completion",
            tensors={name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in tensors.items()},
        )
        with (self.directory / (stem + ".json")).open("x") as stream:
            stream.write(json.dumps(event, indent=2, allow_nan=False) + "\n")

    def _trainer_forward(self, original):
        @wraps(original)
        def forward(module, query, key, value, attention_mask, **kwargs):
            if id(module) not in self.modules or self.hidden.active is None:
                return original(module, query, key, value, attention_mask, **kwargs)
            require(
                query.dtype in (torch.bfloat16, torch.float16) and query.shape[0] == 1,
                "Trainer replay requires one half-precision sequence; no implicit dtype conversion",
            )
            require(
                kwargs.get("dropout", 0.0) == 0 and kwargs.get("s_aux") is None, "Replay excludes dropout and sinks"
            )
            event, tensors = self._base(self.modules[id(module)], original)
            event["layout"] = {
                name: layout(tensor) for name, tensor in (("query", query), ("key", key), ("value", value))
            }
            event["requires_grad"] = {
                name: tensor.requires_grad for name, tensor in (("query", query), ("key", key), ("value", value))
            }
            for name, tensor in (("query", query), ("key", key), ("value", value)):
                tensors[name] = _snapshot(tensor)
            event["module_options"] = {
                "is_causal": module.is_causal,
                "layer_idx": module.layer_idx,
                "attn_implementation": module.config._attn_implementation,
            }
            require(event["module_options"]["attn_implementation"] == "flash_attention_2", "Trainer must use FA2")
            event["kwargs"] = {}
            for name, option in kwargs.items():
                if isinstance(option, torch.Tensor):
                    tensors["kwarg_" + name] = _snapshot(option)
                    event["layout"]["kwarg_" + name] = layout(option)
                else:
                    require(
                        option is None or type(option) in (str, int, float, bool), f"Unsupported attention kwarg {name}"
                    )
                    event["kwargs"][name] = option
            if attention_mask is not None:
                tensors["attention_mask"] = _snapshot(attention_mask)
                event["layout"]["attention_mask"] = layout(attention_mask)
            event["fa_dispatch"] = trainer_dispatch(query, attention_mask, kwargs)
            output = original(module, query, key, value, attention_mask, **kwargs)
            tensors["output"] = _snapshot(output[0])
            event["layout"]["output"] = layout(output[0])
            event["requires_grad"]["output"] = output[0].requires_grad
            self._write(event, tensors)
            return output

        return forward

    def _sampler_operands(self, index, original, layer, query, key, value, kv_cache, attn_metadata, output, kwargs):
        event, tensors = self._base(index, original)
        from vllm.v1.attention.backend import AttentionType
        from vllm.v1.kv_cache_interface import KVQuantMode

        impl = layer.impl
        require(
            impl._kv_quant_mode == KVQuantMode.NONE
            and not impl._is_per_token_head_quant
            and kv_cache.dtype == query.dtype
            and impl.kv_cache_dtype in ("auto", "bfloat16", "float16"),
            "Replay requires unquantized native KV cache",
        )
        require(
            not attn_metadata.use_cascade
            and impl.alibi_slopes is None
            and impl.sinks is None
            and not impl.use_alibi_sqrt
            and all(value is None for value in kwargs.values())
            and attn_metadata.mm_prefix_range_tensor is None
            and attn_metadata.rswa_prefix_lens is None
            and attn_metadata.rswa_window is None
            and impl.chunk_lookback == -1
            and not getattr(layer, "mm_prefix_clamp_sliding_window", False)
            and impl.attn_type == AttentionType.DECODER,
            "Replay excludes altered masks, encoder attention and output quantization",
        )
        size = attn_metadata.num_actual_tokens
        event["requires_grad"] = {
            name: tensor.requires_grad
            for name, tensor in (
                ("query", query),
                ("key", key),
                ("value", value),
                ("kv_cache", kv_cache),
                ("output", output),
            )
        }
        event["layout"] = {
            name: layout(tensor)
            for name, tensor in (
                ("query", query),
                ("key", key),
                ("value", value),
                ("kv_cache", kv_cache),
                ("output", output),
            )
        }
        event["kernel_options"] = {
            "causal": attn_metadata.causal,
            "scale": impl.scale,
            "sliding_window": list(impl.sliding_window),
            "softcap": impl.logits_soft_cap,
            "cache_dtype": impl.kv_cache_dtype,
            "use_td": impl.use_td,
            "max_query_len": attn_metadata.max_query_len,
            "max_seq_len": attn_metadata.max_seq_len,
            "num_actual_tokens": size,
            "seq_threshold_3D": attn_metadata.seq_threshold_3D,
            "num_par_softmax_segments": attn_metadata.num_par_softmax_segments,
            "segment_buffers": {
                name: layout(getattr(attn_metadata, name)) if getattr(attn_metadata, name) is not None else None
                for name in ("softmax_segm_output", "softmax_segm_max", "softmax_segm_expsum")
            },
        }
        require(type(attn_metadata.causal) is bool, "Per-sequence dynamic causal metadata not supported")
        for name, tensor in (("query", query[:size]), ("key", key[:size]), ("value", value[:size])):
            tensors[name] = _snapshot(tensor)
        for name in ("query_start_loc", "seq_lens", "slot_mapping", "block_table"):
            tensor = getattr(attn_metadata, name)
            tensors[name], event["layout"][name] = _snapshot(tensor), layout(tensor)
        for name in ("k_scale", "v_scale"):
            tensor = getattr(layer, "_" + name).expand(len(attn_metadata.seq_lens), kv_cache.shape[1])
            tensors[name], event["layout"][name] = _snapshot(tensor), layout(tensor)
        compact, remapped, physical = compact_blocks(kv_cache, attn_metadata.block_table, attn_metadata.seq_lens)
        tensors.update(kv_cache=compact, compact_block_table=remapped)
        event["original_physical_blocks"] = physical
        event["cache_copy_scope"] = (
            "Referenced native blocks after cache update, including unused tail. Original layout/alignment retained; replay must reproduce native output exactly."
        )
        validate_sampler_rows(tensors, size)
        return event, tensors

    def _sampler_forward(self, index, original):
        @wraps(original)
        def forward(layer, query, key, value, kv_cache, attn_metadata, output, **kwargs):
            if self.hidden.active is None or attn_metadata is None:
                return original(layer, query, key, value, kv_cache, attn_metadata, output=output, **kwargs)
            event, tensors = self._sampler_operands(
                index, original, layer, query, key, value, kv_cache, attn_metadata, output, kwargs
            )
            size = attn_metadata.num_actual_tokens
            result = original(layer, query, key, value, kv_cache, attn_metadata, output=output, **kwargs)
            tensors["output"] = _snapshot(output[:size])
            self._write(event, tensors)
            return result

        return forward

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for owner, name, original, replacement in reversed(self.restore):
            current = getattr(owner, name) if name == "forward" else owner[name]
            require(current is replacement, "Attention observer cannot overwrite a later wrapper")
            if name == "forward":
                setattr(owner, name, original)
            else:
                owner[name] = original
        self.restore.clear()
