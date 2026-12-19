"""Complete TP1 dense-Qwen3 resident-weight comparison, independent of vLLM imports."""

import hashlib
import json
import math
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open

from prime_rl.utils.rl_observation import checkpoint_manifest, digest

CHUNK_BYTES = 8 * 1024 * 1024
VOCAB_NAMES = {"model.embed_tokens.weight", "lm_head.weight"}


def require(condition, message):
    if not condition:
        raise ValueError("Exact weight readback: " + message)


def weight_lock(worker):
    # Worker RPCs may run on different threads; setdefault retains one shared lock.
    return worker.__dict__.setdefault("_prime_weight_lock", threading.RLock())


def validate_load_binding(before, expected, physical, scope):
    require(
        before == expected and before.get("owner") is not None and before.get("complete") is True,
        "physical request-drain state differs",
    )
    require(type(before.get("generation")) is int and before["generation"] >= 0, "invalid physical generation")
    require(
        scope == ("released_parent_upcast" if before["generation"] == 0 else "post_update_fp32"),
        "source scope differs from the physical generation",
    )
    require(physical == {"generation": before["generation"], "complete": True}, "untracked or incomplete physical load")


@contextmanager
def physical_reload(worker):
    """Invalidate before any load; failure can never resurrect an earlier receipt."""
    with weight_lock(worker):
        previous = worker.__dict__.get("_prime_physical_load", {"generation": 0, "complete": True})
        state = {"generation": previous["generation"] + 1, "complete": False}
        worker._prime_physical_load = state
        yield
        worker._prime_physical_load = {**state, "complete": True}


def qwen3_schema(config):
    """Declare supported HF checkpoint names/shapes without inferring missing weights."""
    require(
        config.get("model_type") == "qwen3" and config.get("architectures") == ["Qwen3ForCausalLM"],
        "expected dense Qwen3ForCausalLM",
    )
    require(
        not config.get("tie_word_embeddings", False) and not config.get("attention_bias", False),
        "tied weights and attention biases are unsupported",
    )
    require(
        not any(config.get(key, 0) for key in ("num_experts", "num_local_experts", "n_routed_experts")),
        "MoE weights are unsupported",
    )
    fields = (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
    )
    require(
        all(type(config.get(key)) is int and config[key] > 0 for key in fields), "missing positive model dimensions"
    )
    h, m, layers, heads, kv, d, vocab = (config[key] for key in fields)
    result = {"model.embed_tokens.weight": [vocab, h], "model.norm.weight": [h], "lm_head.weight": [vocab, h]}
    per_layer = {
        "input_layernorm.weight": [h],
        "post_attention_layernorm.weight": [h],
        "self_attn.q_proj.weight": [heads * d, h],
        "self_attn.k_proj.weight": [kv * d, h],
        "self_attn.v_proj.weight": [kv * d, h],
        "self_attn.o_proj.weight": [h, heads * d],
        "self_attn.q_norm.weight": [d],
        "self_attn.k_norm.weight": [d],
        "mlp.gate_proj.weight": [m, h],
        "mlp.up_proj.weight": [m, h],
        "mlp.down_proj.weight": [h, m],
    }
    for layer in range(layers):
        result.update({f"model.layers.{layer}.{key}": shape for key, shape in per_layer.items()})
    return result


def tensor_identity(tensor):
    return (id(tensor), tensor.data_ptr(), tensor._version, tuple(tensor.shape), tensor.stride(), str(tensor.dtype))


def raw_bytes(tensor):
    require(tensor.is_contiguous(), "noncontiguous chunk")
    return tensor.view(torch.uint8).numpy().tobytes()


def compare_weights(
    checkpoint,
    tensors,
    *,
    scope,
    padding,
    chunk_bytes=CHUNK_BYTES,
    artifact_kind="hf_export",
    model_config=None,
):
    """Compare all source elements plus declared zero vocabulary padding in bounded chunks.

    Caller holds the physical-load lock and has paused the engine. A second full
    resident pass and tensor versions also catch in-place writes during traversal.
    Nonpersistent derived buffers are outside the checkpoint-weight population.
    """
    require(sys.byteorder == "little", "only little-endian FP32 byte representation is supported")
    require(scope in {"released_parent_upcast", "post_update_fp32"}, "unknown source scope")
    require(artifact_kind in {"hf_export", "filesystem_broadcast"}, "unknown artifact kind")
    require(scope != "released_parent_upcast" or artifact_kind == "hf_export", "parent requires an HF artifact")
    require(type(chunk_bytes) is int and chunk_bytes >= 4, "invalid chunk size")
    root = Path(checkpoint).resolve()
    require(
        not any(root.glob("*.pt")) and not any(root.glob("*.bin")) and not any(root.glob("*.pth")),
        "torch payloads need a supported streaming reader",
    )
    before = checkpoint_manifest(root)
    stable = None
    if artifact_kind == "filesystem_broadcast":
        require(model_config is not None, "broadcast needs the actual runtime model schema")
        require(not (root / "config.json").exists(), "broadcast must not masquerade as an HF export")
        marker = root / "STABLE"
        stamp = marker.stat()
        stable = {
            "bytes": marker.read_bytes().hex(),
            "stat": [stamp.st_dev, stamp.st_ino, stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns],
        }
        config = model_config
    else:
        config = json.loads((root / "config.json").read_text())
    if scope == "post_update_fp32" and artifact_kind == "hf_export":
        declared = [config[key] for key in ("torch_dtype", "dtype") if key in config]
        require(declared and all(value == "float32" for value in declared), "post-update metadata is not FP32")
    expected = qwen3_schema(config)
    if model_config is not None:
        require(expected == qwen3_schema(model_config), "source and actual model schemas differ")
    require(set(tensors) == set(expected), "resident name population differs from dense Qwen3 schema")
    require(set(padding) <= VOCAB_NAMES, "padding only supports named vocabulary tensors")
    locations, dtypes = {}, {}
    for shard in sorted(root.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as source:
            for name in source.keys():
                require(name not in locations, "duplicate checkpoint tensor " + name)
                require(name in expected, "unexpected checkpoint tensor " + name)
                view = source.get_slice(name)
                require(view.get_shape() == expected[name], "checkpoint shape differs for " + name)
                dtype = view.get_dtype()
                require(
                    dtype in ({"BF16", "F32"} if scope == "released_parent_upcast" else {"F32"}),
                    "source dtype is unsupported for this scope: " + name,
                )
                locations[name], dtypes[name] = shard.name, dtype
    require(set(locations) == set(expected), "checkpoint name population is incomplete")
    index = root / "model.safetensors.index.json"
    if index.exists():
        require(json.loads(index.read_text()).get("weight_map") == locations, "checkpoint index differs")
    versions = {}
    for name, tensor in tensors.items():
        rows = padding.get(name, 0)
        require(type(rows) is int and rows >= 0, "invalid padding rows")
        shape = expected[name].copy()
        shape[0] += rows
        require(
            list(tensor.shape) == shape and tensor.dtype == torch.float32 and tensor.is_contiguous(),
            "resident shape/dtype/layout differs for " + name,
        )
        versions[name] = tensor_identity(tensor)
    records = []
    for name in sorted(expected):
        shape = expected[name]
        row_elements = math.prod(shape[1:])
        require(row_elements * 4 <= chunk_bytes, "one tensor row exceeds chunk budget")
        rows_per_chunk = max(1, chunk_bytes // (4 * row_elements))
        source_raw, expected_fp32, resident_fp32 = (hashlib.sha256() for _ in range(3))
        tensor = tensors[name]
        with safe_open(root / locations[name], framework="pt", device="cpu") as source:
            view = source.get_slice(name)
            for start in range(0, shape[0], rows_per_chunk):
                end = min(shape[0], start + rows_per_chunk)
                value = view[start:end]
                wanted = value.to(torch.float32)
                actual = tensor[start:end].detach().cpu()
                require(
                    torch.isfinite(wanted).all().item() and torch.isfinite(actual).all().item(),
                    "nonfinite tensor " + name,
                )
                wanted_bytes, actual_bytes = raw_bytes(wanted), raw_bytes(actual)
                require(wanted_bytes == actual_bytes, f"FP32 bytes differ for {name} rows {start}:{end}")
                source_raw.update(raw_bytes(value))
                expected_fp32.update(wanted_bytes)
                resident_fp32.update(actual_bytes)
        padded = hashlib.sha256()
        for start in range(shape[0], tensor.shape[0], rows_per_chunk):
            actual = tensor[start : start + rows_per_chunk].detach().cpu()
            content = raw_bytes(actual)
            require(content == bytes(len(content)), "nonzero vocabulary padding for " + name)
            padded.update(content)
        records.append(
            {
                "name": name,
                "resident_name": name,
                "shape": shape,
                "resident_shape": list(tensor.shape),
                "elements": math.prod(shape),
                "source_dtype": dtypes[name],
                "resident_dtype": "F32",
                "source_sha256": source_raw.hexdigest(),
                "expected_fp32_sha256": expected_fp32.hexdigest(),
                "resident_fp32_sha256": resident_fp32.hexdigest(),
                "padding_rows": padding.get(name, 0),
                "padding_bytes": padding.get(name, 0) * row_elements * 4,
                "padding_sha256": padded.hexdigest(),
                "mapping": "identical HF name; TP1 contiguous rows; trailing vocabulary rows are positive FP32 zero",
            }
        )
    for row in records:
        tensor = tensors[row["name"]]
        require(tensor_identity(tensor) == versions[row["name"]], "resident tensor identity/version changed")
        sha = hashlib.sha256()
        flat = tensor.detach().view(-1)
        limit = row["elements"]
        for start in range(0, limit, chunk_bytes // 4):
            sha.update(raw_bytes(flat[start : min(limit, start + chunk_bytes // 4)].cpu()))
        require(sha.hexdigest() == row["resident_fp32_sha256"], "resident tensor changed during readback")
        padded = hashlib.sha256()
        for start in range(limit, flat.numel(), chunk_bytes // 4):
            padded.update(raw_bytes(flat[start : start + chunk_bytes // 4].cpu()))
        require(padded.hexdigest() == row["padding_sha256"], "resident padding changed during readback")
        require(tensor_identity(tensor) == versions[row["name"]], "resident tensor mutated during second pass")
    require(checkpoint_manifest(root) == before, "checkpoint changed during readback")
    if stable is not None:
        stamp = marker.stat()
        require(
            stable
            == {
                "bytes": marker.read_bytes().hex(),
                "stat": [stamp.st_dev, stamp.st_ino, stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns],
            },
            "broadcast STABLE marker changed",
        )
    return {
        "schema_version": 1,
        "status": "passed",
        "scope": scope,
        "artifact_kind": artifact_kind,
        "checkpoint": before,
        "stable_marker": stable,
        "model_config_sha256": digest(config),
        "expected_tensor_schema": expected,
        "comparison_dtype": "float32",
        "conversion": "exact BF16-to-FP32 upcast or FP32 identity"
        if scope == "released_parent_upcast"
        else "FP32 identity only",
        "tensor_count": len(records),
        "elements": sum(row["elements"] for row in records),
        "fp32_bytes": sum(row["elements"] * 4 for row in records),
        "padding_bytes": sum(row["padding_bytes"] for row in records),
        "chunk_bytes": chunk_bytes,
        "tensor_records_sha256": digest(records),
        "tensors": records,
        "population": "all persistent checkpoint weights; nonpersistent derived buffers excluded",
    }
