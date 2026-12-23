"""Opt-in observations of restored AdamW/DCP state before resumed RL work.

This observes model/optimizer/scheduler/Progress restoration. It does not assert
RNG, TrainSource cursor, pending-rollout, or exact asynchronous trajectory replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.checkpoint import DefaultLoadPlanner, FileSystemReader, load
from torch.distributed.checkpoint._nested_dict import flatten_state_dict
from torch.distributed.checkpoint.metadata import TensorStorageMetadata
from torch.distributed.checkpoint.state_dict import get_state_dict
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

PLAN_ENV = "PRIME_RL_CHECKPOINT_OBSERVATION_PLAN"
PIN_ENV = "PRIME_RL_CHECKPOINT_OBSERVATION_SHA256"
SCHEMA = "prime-rl-loaded-checkpoint-observation-v1"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            need(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique)


def write_new(path, value):
    with Path(path).open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def pin(path):
    path = Path(path)
    before = path.stat()
    need(not path.is_symlink() and path.is_file(), f"Not a regular owned input: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    need(file_stamp(before) == file_stamp(after), f"Input changed while hashing: {path}")
    return {"bytes": after.st_size, "sha256": digest}


def file_stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def observer_sources():
    root = Path(__file__).resolve().parents[1]
    return {
        name: pin(root / name)
        for name in ("utils/checkpoint_observation.py", "trainer/rl/train.py", "orchestrator/orchestrator.py")
    }


def require_resume_if_observing(step):
    if os.environ.get(PLAN_ENV) is not None or os.environ.get(PIN_ENV) is not None:
        need(type(step) is int and step > 0, "Checkpoint observation requires an explicit positive resume step")


def scalar_value(value):
    """Preserve exact leaf types, including float values and tuple/list identity."""
    if value is None or type(value) in (str, bool, int):
        return {"type": type(value).__name__, "value": value}
    if type(value) is float:
        need(math.isfinite(value), "Nonfinite scalar state")
        return {"type": "float", "value": value.hex()}
    if type(value) in (list, tuple):
        return {"type": type(value).__name__, "value": [scalar_value(item) for item in value]}
    if type(value) is dict:
        need(all(type(key) is str for key in value), "Unsupported non-string state key")
        return {"type": "dict", "value": {key: scalar_value(value[key]) for key in sorted(value)}}
    raise ValueError(f"Unsupported scalar state type: {type(value).__name__}")


def tensor_digest(value):
    value = value.detach().cpu().contiguous()
    need(bool(torch.isfinite(value).all()), "Nonfinite loaded or saved tensor")
    raw = memoryview(value.reshape(-1).view(torch.uint8).numpy())
    return hashlib.sha256(raw).hexdigest()


def local_tensor_observation(value):
    if isinstance(value, DTensor):
        need(all(isinstance(item, (Shard, Replicate)) for item in value.placements), "Partial DTensor unsupported")
        shape, offsets = compute_local_shape_and_global_offset(value.shape, value.device_mesh, value.placements)
        local = value.to_local()
        need(tuple(local.shape) == shape, "DTensor local shape differs from layout")
        placement = [str(item) for item in value.placements]
        mesh = value.device_mesh.mesh.detach().cpu().tolist()
    else:
        local, offsets, placement, mesh = value, (0,) * value.ndim, [], None
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "offsets": list(offsets),
        "sizes": list(local.shape),
        "sha256": tensor_digest(local),
        "placements": placement,
        "mesh": mesh,
    }


def compare_state(flat, expected):
    need(set(flat) == set(expected), "Restored state keys differ from checkpoint")
    observed = {}
    for name, value in flat.items():
        saved = expected[name]
        if isinstance(value, torch.Tensor):
            need(saved["kind"] == "tensor", f"Restored state kind differs: {name}")
            actual = local_tensor_observation(value)
            need(actual["shape"] == saved["shape"] and actual["dtype"] == saved["dtype"], f"Shape/dtype: {name}")
            chunks = [
                chunk
                for chunk in saved["chunks"]
                if chunk["offsets"] == actual["offsets"] and chunk["sizes"] == actual["sizes"]
            ]
            need(len(chunks) == 1, f"Unsupported or missing saved chunk layout: {name}")
            need(actual["sha256"] == chunks[0]["sha256"], f"Loaded tensor differs from checkpoint: {name}")
            observed[name] = actual
        else:
            actual = scalar_value(value)
            need(saved["kind"] == "scalar" and actual == saved["value"], f"Loaded scalar differs: {name}")
            observed[name] = actual
    return observed


def require_populated_adamw(model, optimizer):
    need(type(optimizer) is torch.optim.AdamW, "Observer supports unwrapped torch AdamW only")
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    need(len(parameters) == len(set(parameters)), "Duplicate optimizer parameter")
    need(set(parameters) == set(model.parameters()), "Observer requires all model parameters in AdamW")
    need(set(optimizer.state) == set(parameters), "Optimizer restoration missing before observation")
    for parameter in parameters:
        state = optimizer.state[parameter]
        need(set(state) == {"step", "exp_avg", "exp_avg_sq"}, "Incomplete or unsupported AdamW restoration")
        need(all(isinstance(value, torch.Tensor) for value in state.values()), "AdamW state must be tensors")
        need(state["step"].numel() == 1 and state["step"].item() > 0, "AdamW update counter was not restored")


def active_plan(checkpoint, step):
    path = os.environ.get(PLAN_ENV)
    digest = os.environ.get(PIN_ENV)
    if path is None and digest is None:
        return None
    need(path is not None and digest is not None, "Observation requires both plan path and SHA256")
    need(pin(path)["sha256"] == digest, "Observation plan pin mismatch")
    plan = read_json(path)
    need(plan["schema"] == SCHEMA and plan["resume_step"] == step, "Wrong observation schema/resume step")
    need(Path(checkpoint).resolve() == Path(plan["trainer_checkpoint"]).resolve(), "Wrong resume checkpoint path")
    need(plan["observer_sources"] == observer_sources(), "Observation source differs from plan")
    need(Path(plan["receipts"]).is_dir(), "Fresh observation receipt directory is missing")
    plan["plan_sha256"] = digest
    return plan


def receipt_identity(plan, role):
    identity = {"schema": SCHEMA, "launch_id": plan["launch_id"], "plan_sha256": plan["plan_sha256"], "role": role}
    if plan.get("simulation") is True:
        identity["simulation"] = True
    return identity


def write_receipt(plan, role, result):
    directory = Path(plan["receipts"])
    temporary = directory / f".{role}.{os.getpid()}.tmp"
    write_new(temporary, {**receipt_identity(plan, role), **result})
    target = directory / f"{role}.json"
    # Link publishes a complete file atomically and refuses to overwrite a stale receipt.
    os.link(temporary, target)
    temporary.unlink()


def verify_receipts(plan):
    roles = [f"trainer-rank-{rank}" for rank in range(plan["world_size"])] + ["orchestrator"]
    results = {}
    for role in roles:
        path = Path(plan["receipts"]) / f"{role}.json"
        if not path.exists():
            continue
        receipt = read_json(path)
        need(
            all(receipt.get(key) == value for key, value in receipt_identity(plan, role).items()), "Stale/wrong receipt"
        )
        need(receipt["status"] == "matched", f"Checkpoint load observation failed: {role}: {receipt.get('error')}")
        results[role] = receipt
    if len(results) != len(roles):
        return None
    for name, expected in plan["trainer_state"].items():
        if expected["kind"] != "tensor":
            continue

        def chunk_identity(chunk):
            return tuple(chunk["offsets"]), tuple(chunk["sizes"]), chunk["sha256"]

        found = {chunk_identity(results[role]["observed"][name]) for role in roles[:-1]}
        need(found == {chunk_identity(chunk) for chunk in expected["chunks"]}, f"Rank coverage differs: {name}")
    return results


def wait_for_receipts(plan):
    deadline = time.monotonic() + plan["timeout_seconds"]
    while time.monotonic() < deadline:
        if verify_receipts(plan) is not None:
            return
        time.sleep(0.2)
    raise TimeoutError("Missing checkpoint load observations; resumed work is not permitted")


def observe_trainer_load(model, optimizer, scheduler, progress, checkpoint, step, output_dir, *, skip_optimizer=False):
    plan = active_plan(checkpoint, step)
    if plan is None:
        return
    role = f"trainer-rank-{dist.get_rank()}"
    try:
        need(not skip_optimizer, "Observation forbids skipped optimizer restoration")
        need(Path(output_dir).resolve() == Path(plan["trainer_output"]).resolve(), "Wrong trainer output path")
        need(dist.get_world_size() == plan["world_size"], "Observation world size differs")
        require_populated_adamw(model, optimizer)
        model_state, optimizer_state = get_state_dict(model, [optimizer])
        flat, _ = flatten_state_dict(
            {
                "app": {
                    "model": model_state,
                    "optimizers": optimizer_state,
                    "scheduler": scheduler.state_dict(),
                    "progress": asdict(progress),
                }
            }
        )
        observed = compare_state(flat, plan["trainer_state"])
        write_receipt(plan, role, {"status": "matched", "observed": observed, "pid": os.getpid()})
    except Exception as error:
        write_receipt(plan, role, {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    wait_for_receipts(plan)


def observe_orchestrator_load(progress, checkpoint, step, output_dir, *, skip_progress=False):
    path = os.environ.get(PLAN_ENV)
    if path is None and os.environ.get(PIN_ENV) is None:
        return
    # The common plan binds both roles to the same copied trainer checkpoint.
    plan = active_plan(read_json(path)["trainer_checkpoint"] if path else "", step)
    try:
        need(not skip_progress, "Observation forbids skipped orchestrator Progress restoration")
        need(
            Path(output_dir).resolve() == Path(plan["orchestrator_output"]).resolve(), "Wrong orchestrator output path"
        )
        need(Path(checkpoint).resolve() == Path(plan["orchestrator_checkpoint"]).resolve(), "Wrong Progress path")
        observed = scalar_value(asdict(progress))
        need(observed == plan["orchestrator_progress"], "Loaded orchestrator Progress differs")
        write_receipt(plan, "orchestrator", {"status": "matched", "observed": observed, "pid": os.getpid()})
    except Exception as error:
        write_receipt(plan, "orchestrator", {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    wait_for_receipts(plan)


def saved_tensor_chunks(value, spec):
    chunks = []
    for chunk in spec.chunks:
        offsets, sizes = list(chunk.offsets), list(chunk.sizes)
        need(len(offsets) == len(sizes) == value.ndim, "Invalid saved tensor dimensions")
        need(
            all(
                0 <= offset and size > 0 and offset + size <= bound
                for offset, size, bound in zip(offsets, sizes, value.shape)
            ),
            "Invalid saved tensor slice",
        )
        slices = tuple(slice(offset, offset + size) for offset, size in zip(offsets, sizes))
        chunks.append({"offsets": offsets, "sizes": sizes, "sha256": tensor_digest(value[slices])})
    for index, left in enumerate(chunks):
        for right in chunks[index + 1 :]:
            overlaps = all(
                max(a, b) < min(a + x, b + y)
                for a, b, x, y in zip(left["offsets"], right["offsets"], left["sizes"], right["sizes"])
            )
            need(not overlaps, "Overlapping saved tensor chunks")
    need(sum(math.prod(chunk["sizes"]) for chunk in chunks) == value.numel(), "Saved chunks do not cover tensor")
    return {"kind": "tensor", "shape": list(value.shape), "dtype": str(value.dtype), "chunks": chunks}


def build_plan(
    checkpoint,
    orchestrator_checkpoint,
    output,
    receipts,
    launch_id,
    world_size,
    step,
    timeout_seconds,
    trainer_output,
    orchestrator_output,
    *,
    simulation=False,
):
    checkpoint, orchestrator_checkpoint = Path(checkpoint).resolve(), Path(orchestrator_checkpoint).resolve()
    output, receipts = Path(output).resolve(), Path(receipts).resolve()
    need(not output.exists() and not receipts.exists(), "Observation output paths must be fresh")
    need(type(world_size) is int and world_size > 0 and type(step) is int and step > 0, "Invalid topology/resume step")
    need(0 < timeout_seconds <= 1800, "Observation gate timeout must be 1–1800 seconds")
    need(type(launch_id) is str and bool(launch_id), "A fresh launch ID is required")
    need(type(simulation) is bool, "Simulation identity must be a boolean")
    inputs = sorted(path for path in checkpoint.iterdir() if path.is_file())
    need(
        {path.name for path in inputs} == {".metadata"} | {path.name for path in inputs if path.suffix == ".distcp"},
        "Unsupported checkpoint contents",
    )
    pins = {str(path): pin(path) for path in inputs + [orchestrator_checkpoint]}
    stamps = {path: file_stamp(path.stat()) for path in inputs + [orchestrator_checkpoint]}
    reader = FileSystemReader(checkpoint)
    metadata = reader.read_metadata()
    expected = {}
    for name, spec in metadata.state_dict_metadata.items():
        need(
            name.startswith(("app.model.", "app.optimizers.", "app.scheduler.", "app.progress.")),
            f"Unsupported checkpoint state: {name}",
        )
        state = {
            name: torch.zeros(spec.size, dtype=spec.properties.dtype)
            if isinstance(spec, TensorStorageMetadata)
            else None
        }
        planner = DefaultLoadPlanner(flatten_state_dict=False)
        load(state, storage_reader=reader, no_dist=True, planner=planner)
        # Byte leaves are replaced in the planner's flattened mapping, unlike
        # tensors which the reader fills in-place.
        value = planner.state_dict[name]
        expected[name] = (
            saved_tensor_chunks(value, spec)
            if isinstance(spec, TensorStorageMetadata)
            else {"kind": "scalar", "value": scalar_value(value)}
        )
    need(any(name.startswith("app.optimizers.state.") for name in expected), "Checkpoint has no AdamW state")
    need(any(name.startswith("app.scheduler.") for name in expected), "Checkpoint has no scheduler state")
    need(any(name.startswith("app.progress.") for name in expected), "Checkpoint has no trainer Progress")
    need(
        expected.get("app.progress.step") == {"kind": "scalar", "value": scalar_value(step)},
        "Saved trainer step differs from selected resume step",
    )
    saved = torch.load(orchestrator_checkpoint, map_location="cpu", weights_only=False)
    need(set(saved) == {"progress"}, "Unsupported orchestrator checkpoint")
    orchestrator_progress = asdict(saved["progress"])
    need(
        type(orchestrator_progress.get("step")) is int and orchestrator_progress["step"] == step + 1,
        "Saved orchestrator next-step differs from selected interval checkpoint",
    )
    need(
        all(file_stamp(path.stat()) == stamp for path, stamp in stamps.items()),
        "Checkpoint changed while creating plan",
    )
    plan = {
        "schema": SCHEMA,
        "simulation": simulation,
        "checkpoint_kind": "single-run-interval",
        "launch_id": launch_id,
        "world_size": world_size,
        "resume_step": step,
        "timeout_seconds": timeout_seconds,
        "trainer_checkpoint": str(checkpoint),
        "orchestrator_checkpoint": str(orchestrator_checkpoint),
        "receipts": str(receipts),
        "observer_sources": observer_sources(),
        "checkpoint_files": pins,
        "trainer_state": expected,
        "trainer_output": str(Path(trainer_output).resolve()),
        "orchestrator_output": str(Path(orchestrator_output).resolve()),
        "orchestrator_progress": scalar_value(orchestrator_progress),
        "scope": "Instrumented post-load model/AdamW/scheduler/Progress checks before resume. No RNG, source cursor or trajectory claim.",
    }
    receipts.mkdir()
    write_new(output, plan)
    return pin(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--orchestrator-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--launch-id", required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=600)
    parser.add_argument("--trainer-output", type=Path, required=True)
    parser.add_argument("--orchestrator-output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build_plan(
                args.checkpoint,
                args.orchestrator_checkpoint,
                args.output,
                args.receipts,
                args.launch_id,
                args.world_size,
                args.step,
                args.timeout_seconds,
                args.trainer_output,
                args.orchestrator_output,
            )
        )
    )


if __name__ == "__main__":
    main()
