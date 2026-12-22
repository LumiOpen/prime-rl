"""Read owned native DCP tensors and compare the final HF export, one tensor at a time.

Supported: Prime-RL AdamW DCP layout, untied HF models, FP32 model/moments,
BF16 or explicitly configured FP32 exports with unchanged parameter names. The
export dtype follows trainer.model.compute_dtype (native default: bfloat16),
never the tensor payload. Every saved model tensor
must be an optimizer parameter. Persistent buffers and frozen saved tensors need
a separate typed audit and are unsupported here. No conversion is invented.
Run after independent terminal checks, with immutable checkpoint/config/export.
"""

import argparse
import hashlib
import json
import math
import sys
import tomllib
import warnings
from collections import Counter
from pathlib import Path

import safetensors
import torch
from inspect_optimizer import inspect as inspect_counters
from safetensors import safe_open
from torch.distributed.checkpoint import CheckpointException, DefaultLoadPlanner, FileSystemReader, load
from torch.distributed.checkpoint.metadata import TensorStorageMetadata

from prime_rl.utils.audit_config import trainer_config

CHUNK_ELEMENTS = 4 * 1024 * 1024
MODEL = "app.model."
OPTIMIZER = "app.optimizers.state."


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            need(key not in result, "Duplicate JSON key: " + key)
            result[key] = value
        return result

    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique)


def stamp(path):
    value = path.stat()
    return (value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def inventory(root):
    root = Path(root)
    entries = sorted(root.rglob("*"))
    need(all(not path.is_symlink() for path in entries), "Symlinked audit inputs unsupported")
    files, stamps = {}, {}
    for path in entries:
        if path.is_dir():
            continue
        need(path.is_file(), "Non-regular audit input")
        before = stamp(path)
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        need(stamp(path) == before, "Input changed while hashing: " + str(path))
        files[path.relative_to(root).as_posix()] = {"sha256": sha, "bytes": before[3]}
        stamps[path] = before
    need(bool(files), "Empty audit input directory")
    return files, stamps


def check_stamps(root, files, stamps):
    entries = list(root.rglob("*"))
    need(all(not path.is_symlink() for path in entries), "Symlink added during audit")
    current = sorted(path.relative_to(root).as_posix() for path in entries if not path.is_dir())
    need(current == sorted(files), "Input directory membership changed during audit")
    need(
        all(not path.is_symlink() and stamp(path) == value for path, value in stamps.items()),
        "Input changed during audit",
    )


def hf_keys(export):
    shards = sorted(export.glob("*.safetensors"))
    need(bool(shards), "No native HF safetensors export")
    index_path = export / "model.safetensors.index.json"
    if index_path.exists():
        index = read_json(index_path)
        expected = index["weight_map"]
        need(isinstance(expected, dict) and bool(expected), "Empty HF index")
        need(
            all(
                isinstance(name, str) and isinstance(path, str) and Path(path).name == path
                for name, path in expected.items()
            ),
            "HF shard path unsupported",
        )
        need(set(expected.values()) == {path.name for path in shards}, "HF shard population differs from index")
    else:
        need([path.name for path in shards] == ["model.safetensors"], "Unindexed native HF shards")
        expected = None
    observed = {}
    for path in shards:
        with safe_open(path, framework="pt", device="cpu") as source:
            for name in source.keys():
                need(name not in observed, "Duplicate HF tensor: " + name)
                observed[name] = path.name
    need(expected is None or expected == observed, "HF index does not exactly describe shard tensors")
    return observed


def validate_chunk_coverage(metadata):
    keys = metadata.state_dict_metadata
    need({index.fqn for index in metadata.storage_data} == set(keys), "DCP metadata/storage key population differs")
    chunks_total = 0
    for key, spec in keys.items():
        if not isinstance(spec, TensorStorageMetadata):
            continue
        shape = tuple(spec.size)
        need(all(type(size) is int and size > 0 for size in shape), "Empty/invalid tensor shape: " + key)
        chunks = spec.chunks
        need(bool(chunks), "Tensor has no saved chunks: " + key)
        offsets = []
        for chunk in chunks:
            start, size = tuple(chunk.offsets), tuple(chunk.sizes)
            need(
                len(start) == len(size) == len(shape)
                and all(type(value) is int and value >= 0 for value in start)
                and all(type(value) is int and value > 0 for value in size)
                and all(offset + length <= bound for offset, length, bound in zip(start, size, shape)),
                "Invalid/out-of-bounds saved chunk: " + key,
            )
            offsets.append(start)
        need(len(set(offsets)) == len(offsets), "Duplicate saved chunk: " + key)
        for position, left in enumerate(chunks):
            for right in chunks[position + 1 :]:
                overlaps = all(
                    max(a, b) < min(a + x, b + y)
                    for a, b, x, y in zip(left.offsets, right.offsets, left.sizes, right.sizes)
                )
                need(not overlaps, "Overlapping saved chunks: " + key)
        need(
            sum(math.prod(chunk.sizes) for chunk in chunks) == math.prod(shape),
            "Saved chunks do not cover full tensor: " + key,
        )
        stored = [index for index in metadata.storage_data if index.fqn == key]
        need(
            len(stored) == len(chunks)
            and all(index.offset is not None for index in stored)
            and {tuple(index.offset) for index in stored} == set(offsets),
            "Saved chunks/storage offsets differ: " + key,
        )
        chunks_total += len(chunks)
    return chunks_total


def load_one(checkpoint, metadata, key):
    spec = metadata.state_dict_metadata[key]
    state = {key: torch.full(spec.size, float("nan"), dtype=spec.properties.dtype, device="cpu")}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="torch.distributed is disabled, unavailable or uninitialized.*")
        load(
            state,
            storage_reader=FileSystemReader(checkpoint),
            no_dist=True,
            planner=DefaultLoadPlanner(flatten_state_dict=False),
        )
    need(set(state) == {key}, "Selective DCP load returned extra state")
    value = state[key]
    need(isinstance(value, torch.Tensor), "Native DCP value is not a tensor: " + key)
    need(
        value.device.type == "cpu"
        and value.is_contiguous()
        and tuple(value.shape) == tuple(spec.size)
        and value.dtype == spec.properties.dtype,
        "Native DCP tensor differs from saved metadata: " + key,
    )
    return value


def tensor_blocks(value):
    flat = value.reshape(-1)
    for start in range(0, flat.numel(), CHUNK_ELEMENTS):
        yield flat[start : start + CHUNK_ELEMENTS]


def bytes_view(value):
    return memoryview(value.reshape(-1).view(torch.uint8).numpy())


def tensor_summary(value):
    digest, nonfinite = hashlib.sha256(), 0
    for block in tensor_blocks(value):
        digest.update(bytes_view(block))
        nonfinite += int((~torch.isfinite(block)).sum().item())
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "elements": value.numel(),
        "nonfinite_elements": nonfinite,
        "contiguous_tensor_bytes_sha256": digest.hexdigest(),
    }


def compare_export(trainer, exported, expected_dtype):
    need(exported.dtype == expected_dtype, "HF dtype differs from authored compute/export dtype")
    need(trainer.shape == exported.shape, "HF tensor shape differs from DCP")
    cast_hash, different_bytes, cast_nonfinite = hashlib.sha256(), 0, 0
    for source, target in zip(tensor_blocks(trainer), tensor_blocks(exported), strict=True):
        cast = source.to(expected_dtype)
        cast_hash.update(bytes_view(cast))
        cast_nonfinite += int((~torch.isfinite(cast)).sum().item())
        different_bytes += int((cast.view(torch.uint8) != target.view(torch.uint8)).sum().item())
    return {
        "comparison": (
            "exact_contiguous_bytes_native_float32"
            if expected_dtype == torch.float32
            else "exact_contiguous_bytes_after_native_bfloat16_cast"
        ),
        "equal": different_bytes == 0,
        "different_bytes": different_bytes,
        "cast_nonfinite_elements": cast_nonfinite,
        "cast_tensor_bytes_sha256": cast_hash.hexdigest(),
    }


def audit(checkpoint, export, config_path, emit, *, recovery_manifest=None):
    checkpoint, export, config_path = (Path(p).resolve() for p in (checkpoint, export, config_path))
    config_stamp = stamp(config_path)
    config_bytes = config_path.read_bytes()
    trainer = trainer_config(tomllib.loads(config_bytes.decode()))
    lora = trainer["model"].get("lora")
    need(
        trainer["model"]["impl"] == "hf" and (lora is None or lora == "None"),
        "Unsupported native implementation or LoRA conversion",
    )
    need(trainer["model"]["optimization_dtype"] == "float32", "Expected authored FP32 optimization")
    export_dtype_name = trainer["model"].get("compute_dtype", "bfloat16")
    need(
        isinstance(export_dtype_name, str) and export_dtype_name in {"bfloat16", "float32"},
        "Unsupported authored compute/export dtype",
    )
    export_dtype = getattr(torch, export_dtype_name)
    need(
        trainer["ckpt"]["weights"]["save_format"] == "safetensors"
        and not trainer["ckpt"]["weights"].get("save_adapter_separately", False),
        "Unsupported HF weight format or adapter export",
    )
    need(export.name == checkpoint.parent.name, "DCP/export step directories differ")
    need((export / "STABLE").is_file(), "HF export is not STABLE")
    checkpoint_files, checkpoint_stamps = inventory(checkpoint)
    export_files, export_stamps = inventory(export)
    model_config = read_json(export / "config.json")
    if export_dtype_name == "float32":
        dtype_fields = [model_config[key] for key in ("dtype", "torch_dtype") if key in model_config]
        need(
            bool(dtype_fields) and all(value == "float32" for value in dtype_fields),
            "FP32 HF export metadata must explicitly declare float32",
        )
    need(
        model_config.get("tie_word_embeddings") is False,
        "Tied/unknown embeddings require explicit native conversion audit",
    )
    counters = inspect_counters(checkpoint, config_path, recovery_manifest=recovery_manifest)
    metadata = FileSystemReader(checkpoint).read_metadata()
    chunk_count = validate_chunk_coverage(metadata)
    keys = metadata.state_dict_metadata
    model_keys = {key for key in keys if key.startswith(MODEL)}
    need(bool(model_keys), "No DCP model tensors")
    parameters = {
        row["key"].removeprefix(OPTIMIZER).removesuffix(".step")
        for row in counters["records"]
        if row["key"].startswith(OPTIMIZER) and row["key"].endswith(".step")
    }
    moments = {OPTIMIZER + name + suffix for name in parameters for suffix in (".exp_avg", ".exp_avg_sq")}
    step_keys = {OPTIMIZER + name + ".step" for name in parameters}
    optimizer_keys = {key for key in keys if key.startswith(OPTIMIZER)}
    need(optimizer_keys == moments | step_keys, "Unsupported/missing/extra native AdamW tensor state")
    need(
        {MODEL + name for name in parameters} == model_keys,
        "Optimizer membership must exactly cover saved model tensors; "
        "missing optimizer state, persistent buffers and frozen saved tensors are unsupported",
    )
    need(
        {key for key, value in keys.items() if isinstance(value, TensorStorageMetadata)}
        == model_keys | moments | step_keys,
        "Unexpected native checkpoint tensor namespace",
    )
    hf_map = hf_keys(export)
    need(
        {key.removeprefix(MODEL) for key in model_keys} == set(hf_map),
        "Unsupported DCP/HF key conversion: missing="
        + repr(sorted({key.removeprefix(MODEL) for key in model_keys} - set(hf_map)))
        + " extra="
        + repr(sorted(set(hf_map) - {key.removeprefix(MODEL) for key in model_keys})),
    )
    for key in model_keys | moments:
        spec = keys[key]
        need(
            isinstance(spec, TensorStorageMetadata) and spec.properties.dtype == torch.float32,
            "Unsupported DCP model/moment dtype: " + key,
        )
        if key in moments:
            model_key = MODEL + key.removeprefix(OPTIMIZER).rsplit(".", 1)[0]
            need(spec.size == keys[model_key].size, "Optimizer moment shape mismatch: " + key)
    counts, layouts, failed = Counter(), Counter(), []
    for key in sorted(model_keys):
        value = load_one(checkpoint, metadata, key)
        name = key.removeprefix(MODEL)
        with safe_open(export / hf_map[name], framework="pt", device="cpu") as source:
            exported = source.get_tensor(name)
            row = {
                "key": key,
                "hf_key": name,
                "hf_shard": hf_map[name],
                "saved_dcp_chunks": len(keys[key].chunks),
                "dcp": tensor_summary(value),
                "hf": tensor_summary(exported),
                **compare_export(value, exported, export_dtype),
            }
        row["passed"] = (
            row["equal"]
            and row["cast_nonfinite_elements"] == 0
            and row["dcp"]["nonfinite_elements"] == row["hf"]["nonfinite_elements"] == 0
        )
        if not row["passed"]:
            failed.append(key)
        counts["model_tensors"] += 1
        counts["model_elements"] += value.numel()
        layouts["model:" + str(value.dtype) + ":" + repr(list(value.shape))] += 1
        layouts["hf:" + str(exported.dtype) + ":" + repr(list(exported.shape))] += 1
        emit(row)
        del value, exported
    for key in sorted(moments):
        value = load_one(checkpoint, metadata, key)
        row = {"key": key, "saved_dcp_chunks": len(keys[key].chunks), "dcp": tensor_summary(value)}
        row["passed"] = row["dcp"]["nonfinite_elements"] == 0
        if not row["passed"]:
            failed.append(key)
        counts["moment_tensors"] += 1
        counts["moment_elements"] += value.numel()
        layouts["moment:" + str(value.dtype) + ":" + repr(list(value.shape))] += 1
        emit(row)
        del value
    check_stamps(checkpoint, checkpoint_files, checkpoint_stamps)
    check_stamps(export, export_files, export_stamps)
    need(
        stamp(config_path) == config_stamp and config_path.read_bytes() == config_bytes,
        "Authored config changed during audit",
    )
    if recovery_manifest is not None:
        need(hashlib.sha256(Path(recovery_manifest).read_bytes()).hexdigest()
             == counters["recovery"]["manifest_sha256"], "Recovery manifest changed during tensor audit")
    return {
        "status": "passed" if not failed else "failed",
        "failed_tensors": failed,
        "classification": "UNQUALIFIED_DIAGNOSTIC",
        "counts": dict(counts),
        "dtype_shape_counts": dict(layouts),
        "optimizer_counters": counters,
        "saved_tensor_chunks_verified": chunk_count,
        "all_saved_model_tensors_have_optimizer_state": True,
        "checkpoint_files": checkpoint_files,
        "hf_export_files": export_files,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "torch_version": torch.__version__,
        "safetensors_version": safetensors.__version__,
        "host_byteorder": sys.byteorder,
        "native_layout_base_commit": "1d524660653065775b007bae53f09e24196da7c5",
        "export_dtype": export_dtype_name,
        "export_policy": "trainer.model.compute_dtype; absent means bfloat16",
        "scope": "Complete model/moment finiteness and same-name HF byte checks at the authored compute/export dtype, with outcomes in per-tensor records; native saved counters checked separately inside this report. Public DCP selective loading compatibility observed only for this inspection runtime. No native execution authentication, terminal shutdown, forward equivalence, tokenizer semantics or numerical trainer/sampler qualification.",
        "release_eligible": False,
        "descendant_reuse_allowed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "export", "config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--recovery-manifest", type=Path, help="Explicit native sealed recovery.json; metadata binding only")
    args = parser.parse_args()
    need(
        not args.output.resolve().is_relative_to(args.checkpoint.resolve())
        and not args.output.resolve().is_relative_to(args.export.resolve()),
        "Keep audit outside model artifacts",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    record_count = 0
    with (args.output / "tensor-records.jsonl").open("x") as records:

        def emit(row):
            nonlocal record_count
            records.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            records.flush()
            record_count += 1

        try:
            report = audit(args.checkpoint, args.export, args.config, emit, recovery_manifest=args.recovery_manifest)
        except (Exception, CheckpointException) as error:
            report = {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "completed_tensor_records": record_count,
                "classification": "UNQUALIFIED_DIAGNOSTIC",
                "release_eligible": False,
                "descendant_reuse_allowed": False,
            }
    report["inspector_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["counter_inspector_sha256"] = hashlib.sha256(
        Path(__file__).with_name("inspect_optimizer.py").read_bytes()
    ).hexdigest()
    with (args.output / "tensor-records.jsonl").open("rb") as stream:
        report["tensor_records_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    with (args.output / "report.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in {"optimizer_counters", "checkpoint_files", "hf_export_files", "dtype_shape_counts"}
            }
        )
    )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
