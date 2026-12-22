"""Inspect an owned Prime-RL AdamW DCP checkpoint without loading model tensors.

This is counter/scheduler readback, not authentication or numerical qualification.
Use only after the native process has stopped and the checkpoint is immutable.
"""

import argparse
import copy
import hashlib
import io
import json
import math
import re
import tomllib
from pathlib import Path

import torch
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint._nested_dict import flatten_state_dict

from prime_rl.utils.audit_config import trainer_config


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scheduler_reference(trainer, groups, initial_step=None):
    """Replay the native cosine constructor and step order on scalar CPU parameters."""
    steps, config = trainer["max_steps"], trainer["scheduler"]
    warmup, lr, minimum = config["warmup_steps"], trainer["optim"]["lr"], config["min_lr"]
    need(config["type"] == "cosine", "Only the native cosine schedule is supported")
    need(type(warmup) is int and warmup >= 0, "Invalid authored warmup_steps")
    need(all(type(v) in (int, float) and math.isfinite(v) for v in (lr, minimum))
         and lr > 0 and 0 <= minimum <= lr, "Invalid authored learning rates")
    need(warmup != steps, "Native cosine has zero decay duration when warmup_steps equals max_steps")
    optimizer = torch.optim.AdamW([{"params": [torch.nn.Parameter(torch.zeros(()))]} for _ in groups], lr=lr)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR
    if warmup:
        linear = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=minimum / lr if minimum > 0 else 1e-8, end_factor=1.0, total_iters=warmup)
        decay = cosine(optimizer, T_max=steps - warmup, eta_min=minimum)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [linear, decay], milestones=[warmup])
    else:
        scheduler = cosine(optimizer, T_max=steps, eta_min=minimum)
    initial = None
    for step in range(1, steps + 1):
        optimizer.step()
        scheduler.step()
        if step == initial_step:
            initial = copy.deepcopy(scheduler.state_dict())
    return scheduler.state_dict(), [group["lr"] for group in optimizer.param_groups], initial


def recovery_context(trainer, path):
    """Bind declared recovery metadata; execution and source revalidation remain native gates."""
    authored = trainer["ckpt"].get("resume_step")
    if authored == "None":
        authored = None  # Native TOML's explicit null spelling.
    need(authored is None or type(authored) is int and 0 < authored < trainer["max_steps"],
         "Invalid authored resume_step")
    if path is None:
        return authored, None, None
    need(authored is None, "Choose native recovery metadata or authored resume_step, not both")
    from prime_rl.utils import recovery_plan
    from prime_rl.utils.recovery_plan import digest, science, trainer_receipts, validate_document

    def unique(pairs):
        value = {}
        for key, item in pairs:
            need(key not in value, "Duplicate recovery JSON key: " + key)
            value[key] = item
        return value

    raw = Path(path).read_bytes()
    document = json.loads(raw, object_pairs_hook=unique)
    validate_document(document)
    retained = document["restore"]
    need(retained is not None and retained["step"] < trainer["max_steps"], "Expected an earlier native restore step")
    need(science({"trainer": trainer})["trainer"] == retained["science"]["trainer"],
         "Trainer science differs from the sealed source; supply the original trainer.effective.toml without resolving new defaults")
    step = retained["step"]
    receipts = trainer_receipts(retained)
    for row in receipts:
        evidence = row["payload"]["evidence"]
        need(evidence["optimizer_steps"] == [step] and type(evidence["progress"]["step"]) is int
             and evidence["progress"]["step"] == step and type(evidence["scheduler_last_epoch"]) is int
             and evidence["scheduler_last_epoch"] == step and type(evidence["optimizer_state_count"]) is int
             and evidence["optimizer_state_count"] > 0,
             "Recovery receipt does not identify the declared complete optimizer interval")
    return step, {"manifest_sha256": hashlib.sha256(raw).hexdigest(), "identity_sha256": digest(document),
                  "recovery_plan_sha256": sha(recovery_plan.__file__),
                  "source_observation_id": retained["source"]["observation_id"],
                  "trainer_receipts": [row["receipt"] for row in receipts],
                  "verification": "native manifest structure and trainer science; source bytes and actual restore not revalidated"}, receipts


def inspect(checkpoint, config_path, *, recovery_manifest=None):
    checkpoint, config_path = Path(checkpoint).resolve(), Path(config_path)
    config_bytes = config_path.read_bytes()
    config = tomllib.loads(config_bytes.decode())
    trainer = trainer_config(config)
    steps = trainer["max_steps"]
    need(type(steps) is int and steps > 0, "Invalid update horizon")
    need(trainer.get("max_concurrent_runs", 1) == 1, "Only single-run checkpoints supported")
    need(trainer["optim"]["type"] == "adamw", "Only native AdamW counters supported")
    need(not trainer["ckpt"].get("weights_only", False) and not any(
        trainer["ckpt"].get(key, False) for key in ("skip_optimizer", "skip_scheduler", "skip_progress")),
        "Audit requires full optimizer, scheduler and progress state")
    initial_step, recovery, restore_receipts = recovery_context(trainer, recovery_manifest)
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
    need(type(selected.get("app.progress.step")) is int and selected["app.progress.step"] == steps,
         "Progress step mismatch")
    expected, rates, initial = scheduler_reference(trainer, groups, initial_step)
    expected_flat, _ = flatten_state_dict({"app": {"scheduler": expected}})
    actual = {key: value for key, value in selected.items() if key.startswith("app.scheduler.")}
    need(json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(expected_flat, sort_keys=True, allow_nan=False),
         "Saved scheduler state differs from the authored native cosine schedule")
    if restore_receipts is not None:
        from prime_rl.utils.recovery_plan import digest
        need(all(row["payload"]["evidence"]["scheduler_state_sha256"] == digest(initial)
                 for row in restore_receipts), "Recovery scheduler state differs from the authored initial step")
    for index, name in enumerate(sorted(groups, key=lambda name: int(name.split(".")[-2]))):
        prefix = name.removesuffix("params")
        need(
            all(type(selected.get(prefix + key)) in (int, float) for key in ("lr", "initial_lr"))
            and selected[prefix + "lr"] == rates[index] and selected[prefix + "initial_lr"] == trainer["optim"]["lr"],
            "Optimizer learning rate mismatch",
        )
    if recovery_manifest is not None:
        need(sha(recovery_manifest) == recovery["manifest_sha256"], "Recovery manifest changed during audit")
    return {
        "classification": "UNQUALIFIED_DIAGNOSTIC",
        "expected_updates": steps,
        "expected_updates_semantics": "absolute saved optimizer counter, not updates executed by this attempt",
        "absolute_final_step": steps,
        "declared_initial_step": initial_step,
        "updates_since_declared_initial_step": None if initial_step is None else steps - initial_step,
        "recovery": recovery,
        "scheduler": {"type": "cosine", "warmup_steps": trainer["scheduler"]["warmup_steps"],
                      "reference_state": expected, "final_learning_rates": rates},
        "optimizer_counter_count": len(counters),
        "all_optimizer_counters_equal": steps,
        "all_declared_optimizer_parameters_covered": True,
        "full_checkpoint_stable_marker_present": (checkpoint.parent / "STABLE").is_file(),
        "metadata_sha256": metadata_hash,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "auditor_torch_version": torch.__version__,
        "records": records,
        "scope": "Native saved absolute counters, progress and authored cosine scheduler only; every referenced storage range exists. Exact scheduler replay requires the training PyTorch runtime; native recovery manifests do not record its version. Initial step is declared metadata; updates_since_declared_initial_step is arithmetic, not proof of restore or executed updates. Native completion owns restore, source identity and process authentication. Single-run native DCP save does not write STABLE; require separate terminal evidence. No full tensor content, finiteness, DCP-to-HF equivalence or numerical qualification.",
        "release_eligible": False,
        "descendant_reuse_allowed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="Original effective trainer or combined RL TOML")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recovery-manifest", type=Path, help="Explicit native sealed recovery.json; metadata binding only")
    args = parser.parse_args()
    need(not args.output.resolve().is_relative_to(args.checkpoint.resolve()), "Keep audit outside model artifacts")
    report = inspect(args.checkpoint, args.config, recovery_manifest=args.recovery_manifest)
    report["inspector_sha256"] = sha(__file__)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "records"}))


if __name__ == "__main__":
    main()
