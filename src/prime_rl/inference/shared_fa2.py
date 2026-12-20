"""Opt-in all-layer BF16 FA2 diagnostic; gathers paged KV, without a speed claim."""

import hashlib
import importlib
import importlib.machinery
import inspect
import math
from functools import wraps
from pathlib import Path

import torch

from prime_rl.utils.attention_observer import require


def compiled_provider_receipt(expected_provider_sha256, expected_interface_sha256):
    """Identify and require the actual compiled FA2 provider in this process."""
    package = importlib.import_module("flash_attn")
    interface = importlib.import_module("flash_attn.flash_attn_interface")
    provider = getattr(interface, "flash_attn_gpu", None)
    origin = getattr(provider, "__file__", "")
    require(
        isinstance(origin, str)
        and any(origin.endswith(suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES)
        and not getattr(interface, "USE_TRITON_ROCM", False),
        "Shared FA2 requires the compiled CUDA/ROCm provider",
    )
    functions = (interface.flash_attn_func, interface.flash_attn_varlen_func)
    require(
        functions == (package.flash_attn_func, package.flash_attn_varlen_func)
        and all(inspect.getmodule(function) is interface for function in functions),
        "Shared FA2 package exports do not identify the selected native interface",
    )
    identities = {}
    for name, filename, expected in (
        ("compiled_provider", origin, expected_provider_sha256),
        ("interface", interface.__file__, expected_interface_sha256),
    ):
        path = Path(filename).resolve()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        require(digest == expected, f"Shared FA2 {name} hash differs from the explicit expected provider")
        identities[name] = {"path": str(path), "sha256": digest, "bytes": path.stat().st_size}
    return {"provider_module": provider.__name__, "use_triton_rocm": False, **identities}


def shared_worker_controls(worker, native, *, option_name, options):
    from prime_rl.inference.hf_transformers_ops import inspect_hf_qwen3_modules, validate_transformers_qwen3
    from prime_rl.utils.attention_observer import source_pin

    config, model = worker.vllm_config, worker.model_runner.model
    validate_transformers_qwen3(config)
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
        and additional.get(option_name) == options,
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


def gather_paged_kv(cache, table, lengths):
    """Gather logical BHN2D cache on its device, excluding unused tail slots."""
    require(
        cache.ndim == 4 and cache.dtype == torch.bfloat16 and cache.shape[-1] % 2 == 0,
        "Shared FA2 requires an unquantized BF16 BHN2D cache",
    )
    require(
        table.ndim == 2 and lengths.ndim == 1 and len(table) == len(lengths) > 0,
        "Shared FA2 cache metadata batch differs",
    )
    require(
        table.dtype in (torch.int32, torch.int64) and lengths.dtype in (torch.int32, torch.int64),
        "Shared FA2 cache indices must be integers",
    )
    block_size, half = cache.shape[2], cache.shape[-1] // 2
    require(block_size > 0, "Shared FA2 cache blocks are empty")
    rows, offsets = [], [0]
    for batch, length in enumerate(lengths.tolist()):
        require(length > 0, "Shared FA2 requires positive sequence lengths")
        count = (length + block_size - 1) // block_size
        require(count <= table.shape[1], "Shared FA2 block table omits active context")
        blocks = table[batch, :count].to(device=cache.device, dtype=torch.long)
        require(bool(((blocks >= 0) & (blocks < len(cache))).all()), "Shared FA2 active block is outside cache")
        row = cache.index_select(0, blocks).transpose(1, 2).reshape(-1, cache.shape[1], 2 * half)[:length]
        rows.append(row)
        offsets.append(offsets[-1] + length)
    values = torch.cat(rows)
    return (
        values[..., :half].contiguous(),
        values[..., half:].contiguous(),
        torch.tensor(offsets, dtype=torch.int32, device=cache.device),
    )


def prepare_call(query, key, value, cache, metadata, impl):
    """Validate actual cache contents and bottom-right causal query positions."""
    require(
        metadata is not None and metadata.causal is True and not metadata.use_cascade,
        "Shared FA2 requires causal decoder metadata without cascade",
    )
    require(
        all(
            getattr(metadata, name, None) is None
            for name in ("mm_prefix_range", "mm_prefix_range_tensor", "rswa_prefix_lens", "rswa_window")
        ),
        "Shared FA2 does not support modified prefix or sliding-window masks",
    )
    require(
        impl.kv_cache_dtype in ("auto", "bfloat16")
        and impl.alibi_slopes is None
        and getattr(impl, "sinks", None) is None,
        "Shared FA2 excludes quantized cache, ALiBi and attention sinks",
    )
    require(not getattr(impl, "_is_per_token_head_quant", False), "Shared FA2 excludes per-head quantization")
    require(getattr(impl, "chunk_lookback", -1) == -1, "Shared FA2 excludes block-local chunk masks")
    require(
        query.ndim == key.ndim == value.ndim == 3
        and query.dtype == key.dtype == value.dtype == cache.dtype == torch.bfloat16,
        "Shared FA2 requires BF16 Q/K/V",
    )
    size = metadata.num_actual_tokens
    require(
        type(size) is int and 0 < size <= len(query) and size <= len(key) and size <= len(value),
        "Shared FA2 actual query population differs",
    )
    require(
        metadata.slot_mapping.ndim == 1
        and metadata.slot_mapping.dtype in (torch.int32, torch.int64)
        and len(metadata.slot_mapping) >= size,
        "Shared FA2 slot mapping must contain integer current-token slots",
    )
    require(
        query.shape[1:] == (impl.num_heads, impl.head_size)
        and key.shape[1:] == value.shape[1:] == (impl.num_kv_heads, impl.head_size)
        and impl.num_heads % impl.num_kv_heads == 0
        and cache.shape[1] == impl.num_kv_heads
        and cache.shape[-1] == 2 * impl.head_size,
        "Shared FA2 head/GQA geometry differs",
    )
    starts, lengths = metadata.query_start_loc, metadata.seq_lens
    require(
        starts.dtype in (torch.int32, torch.int64) and starts.ndim == 1,
        "Shared FA2 query offsets must be integer vectors",
    )
    boundaries, sizes = starts.tolist(), lengths.tolist()
    require(
        len(boundaries) == len(sizes) + 1 and boundaries[0] == 0 and boundaries[-1] == size,
        "Shared FA2 query offsets differ from actual tokens",
    )
    require(
        all(0 < end - begin <= length for begin, end, length in zip(boundaries, boundaries[1:], sizes)),
        "Shared FA2 queries must be nonempty suffixes of their cached sequences",
    )
    dense_key, dense_value, cu_k = gather_paged_kv(cache, metadata.block_table, lengths)
    offset = 0
    for batch, (begin, end, length) in enumerate(zip(boundaries, boundaries[1:], sizes)):
        count = end - begin
        require(
            torch.equal(dense_key[offset + length - count : offset + length], key[begin:end])
            and torch.equal(dense_value[offset + length - count : offset + length], value[begin:end]),
            "Shared FA2 cache lacks current post-RoPE K/V; cache update must precede attention",
        )
        positions = torch.arange(length - count, length, device=cache.device)
        blocks = metadata.block_table[batch].to(cache.device)[positions // cache.shape[2]].long()
        expected_slots = blocks * cache.shape[2] + positions % cache.shape[2]
        require(
            torch.equal(metadata.slot_mapping[begin:end].to(expected_slots), expected_slots),
            "Shared FA2 slot mapping differs from causal suffix positions",
        )
        offset += length
    window = tuple(impl.sliding_window)
    require(
        len(window) == 2 and all(type(x) is int and x >= -1 for x in window),
        "Shared FA2 sliding-window convention differs",
    )
    require(math.isfinite(impl.scale) and impl.scale > 0, "Shared FA2 requires a positive finite scale")
    softcap = impl.logits_soft_cap or 0.0
    require(softcap == 0.0, "Shared FA2 excludes softcap; the pinned ROCm CK provider ignores it")
    require(
        metadata.max_query_len >= max(b - a for a, b in zip(boundaries, boundaries[1:]))
        and metadata.max_seq_len >= max(sizes),
        "Shared FA2 maximum lengths understate actual sequences",
    )
    return (
        query[:size],
        dense_key,
        dense_value,
        starts.to(device=query.device, dtype=torch.int32),
        cu_k,
        {"dropout_p": 0.0, "softmax_scale": impl.scale, "causal": True, "window_size": window, "softcap": softcap},
    )


def dispatch(arguments, dense, varlen):
    query, key, value, cu_q, cu_k, options = arguments
    q_sizes, k_sizes = cu_q.diff().tolist(), cu_k.diff().tolist()
    if len(q_sizes) == 1 and q_sizes == k_sizes:
        return dense(query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0), **options)[0], "dense"
    return varlen(query, key, value, cu_q, cu_k, max(q_sizes), max(k_sizes), **options), "varlen"


class SharedFA2Attention:
    """Own instance-level wrappers and restore them without changing class methods."""

    def __init__(self, instances, dense, varlen):
        require(instances and set(instances) == set(range(len(instances))), "Shared FA2 requires every decoder layer")
        require(
            all("forward" not in instance.__dict__ for instance in instances.values()),
            "Shared FA2 refuses an existing instance forward wrapper",
        )
        self.instances, self.calls, self.wrappers = instances, {}, {}
        self.dense, self.varlen = dense, varlen
        self.closed = False
        for index, instance in instances.items():
            self.calls[index] = {"dense": 0, "varlen": 0, "tokens": 0}
            wrapper = self._forward(index, instance, instance.forward)
            self.wrappers[index] = wrapper
            instance.forward = wrapper

    def _forward(self, index, impl, original):
        @wraps(original)
        def forward(
            layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None, output_block_scale=None
        ):
            require(query.is_cuda and query.device == kv_cache.device, "Shared FA2 requires live GPU operands")
            require(output_scale is None and output_block_scale is None, "Shared FA2 excludes output quantization")
            require(output.dtype == query.dtype and output.shape == query.shape, "Shared FA2 output layout differs")
            arguments = prepare_call(query, key, value, kv_cache, attn_metadata, impl)
            result, mode = dispatch(arguments, self.dense, self.varlen)
            size = attn_metadata.num_actual_tokens
            require(
                result.shape == output[:size].shape and result.dtype == torch.bfloat16,
                "Shared FA2 kernel returned a different shape or dtype",
            )
            output[:size].copy_(result)
            self.calls[index][mode] += 1
            self.calls[index]["tokens"] += size
            return output

        return forward

    def close(self):
        if not self.closed:
            require(
                all(instance.forward is self.wrappers[index] for index, instance in self.instances.items()),
                "Shared FA2 cannot remove a replacement wrapper",
            )
            for instance in self.instances.values():
                del instance.forward
            self.closed = True
        return {
            "closed": self.closed,
            "calls": self.calls,
            "scope": "All-layer BF16 FA2 arithmetic diagnostic; GPU KV gather and CPU metadata synchronization are not an efficient serving path.",
        }
