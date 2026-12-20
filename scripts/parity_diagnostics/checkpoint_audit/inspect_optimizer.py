"""Inspect an owned Prime-RL AdamW DCP checkpoint without loading model tensors.

This is counter/scheduler readback, not authentication or numerical qualification.
Use only after the native process has stopped and the checkpoint is immutable.
"""

import argparse
import hashlib
import io
import json
import re
import tomllib
from pathlib import Path

import torch
from torch.distributed.checkpoint import FileSystemReader

from prime_rl.utils.audit_config import trainer_config


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect(checkpoint, config_path):
    checkpoint, config_path = Path(checkpoint).resolve(), Path(config_path)
    config = tomllib.loads(config_path.read_text())
    trainer = trainer_config(config)
    steps = trainer["max_steps"]
    need(type(steps) is int and steps > 0, "Invalid update horizon")
    need(trainer.get("max_concurrent_runs", 1) == 1, "Only single-run checkpoints supported")
    need(trainer["optim"]["type"] == "adamw", "Only native AdamW counters supported")
    need(trainer["ckpt"].get("resume_step") is None, "Resumed optimizer baseline requires a separate audit")
    need(
        trainer["scheduler"]["type"] == "cosine" and trainer["scheduler"]["warmup_steps"] == 0,
        "This readback expects the authored no-warmup cosine schedule",
    )
    need(checkpoint.name == "trainer" and checkpoint.parent.name == f"step_{steps}", "Wrong final checkpoint path")
    metadata_hash = sha(checkpoint / ".metadata")
    metadata = FileSystemReader(checkpoint).read_metadata()
    records, selected = [], {}
    for index, info in metadata.storage_data.items():
        relative = Path(info.relative_path)
        path = checkpoint / relative
        need(
            not relative.is_absolute()
            and ".." not in relative.parts
            and not path.is_symlink()
            and path.is_file()
            and path.resolve().is_relative_to(checkpoint),
            "Invalid/missing DCP storage file",
        )
        need(
            type(info.offset) is int
            and type(info.length) is int
            and info.offset >= 0
            and info.length > 0
            and info.offset + info.length <= path.stat().st_size,
            "Truncated/invalid DCP storage range",
        )
        name = index.fqn
        counter = name.startswith("app.optimizers.state.") and name.endswith(".step")
        if not (
            counter
            or name.startswith("app.progress.")
            or name.startswith("app.scheduler.")
            or name.startswith("app.optimizers.param_groups.")
        ):
            continue
        need(name not in selected, "Unsupported duplicated scalar chunks")
        with path.open("rb") as stream:
            stream.seek(info.offset)
            raw = stream.read(info.length)
        need(len(raw) == info.length, "Truncated DCP scalar")
        value = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if isinstance(value, torch.Tensor):
            need(value.numel() == 1, "Non-scalar optimizer counter")
            value = value.item()
        selected[name] = value
        records.append(
            {
                "key": name,
                "value": value,
                "storage_file": relative.as_posix(),
                "offset": info.offset,
                "length": info.length,
                "bytes_sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    need(sha(checkpoint / ".metadata") == metadata_hash, "Checkpoint metadata changed during inspection")
    counters = {
        name.removeprefix("app.optimizers.state.").removesuffix(".step"): value
        for name, value in selected.items()
        if name.startswith("app.optimizers.state.") and name.endswith(".step")
    }
    groups = {
        name: value
        for name, value in selected.items()
        if re.fullmatch(r"app\.optimizers\.param_groups\.\d+\.params", name)
    }
    need(bool(groups), "No native optimizer parameter groups")
    need(
        all(
            isinstance(values, list) and values and all(isinstance(p, str) for p in values)
            for values in groups.values()
        ),
        "Invalid native optimizer parameter groups",
    )
    parameters = [name for values in groups.values() for name in values]
    need(len(parameters) == len(set(parameters)), "Duplicate optimizer parameter membership")
    need(set(counters) == set(parameters), "Optimizer counters do not cover all parameter groups")
    need(
        all(type(value) in (int, float) and value == steps for value in counters.values()), "Optimizer counter mismatch"
    )
    need(selected.get("app.progress.step") == steps, "Progress step mismatch")
    lr, min_lr = trainer["optim"]["lr"], trainer["scheduler"]["min_lr"]
    expected = {
        "T_max": steps,
        "eta_min": min_lr,
        "last_epoch": steps,
        "_step_count": steps + 1,
        "base_lrs": [lr] * len(groups),
        "_last_lr": [min_lr] * len(groups),
    }
    for key, value in expected.items():
        need(selected.get("app.scheduler." + key) == value, "Scheduler mismatch: " + key)
    for name in groups:
        prefix = name.removesuffix("params")
        need(
            selected.get(prefix + "lr") == min_lr and selected.get(prefix + "initial_lr") == lr,
            "Optimizer learning rate mismatch",
        )
    return {
        "classification": "UNQUALIFIED_DIAGNOSTIC",
        "expected_updates": steps,
        "optimizer_counter_count": len(counters),
        "all_optimizer_counters_equal": steps,
        "all_declared_optimizer_parameters_covered": True,
        "full_checkpoint_stable_marker_present": (checkpoint.parent / "STABLE").is_file(),
        "metadata_sha256": metadata_hash,
        "config_sha256": sha(config_path),
        "native_torch_version": torch.__version__,
        "records": records,
        "scope": "Native saved counters, progress and scheduler only; every referenced storage range exists. Single-run native DCP save does not write STABLE; require separate trainer/process terminal evidence. No full tensor content, finiteness, DCP-to-HF equivalence, terminal shutdown, producer authentication or numerical qualification.",
        "release_eligible": False,
        "descendant_reuse_allowed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect(args.checkpoint, args.config)
    report["inspector_sha256"] = sha(__file__)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "records"}))


if __name__ == "__main__":
    main()
