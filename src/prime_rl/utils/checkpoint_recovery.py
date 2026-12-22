"""Explicit stopped-attempt checkpoint recovery; no scheduler or weight-only fallback."""

import argparse
import copy
import json
import os
import random
import tempfile
import tomllib
from dataclasses import asdict
from pathlib import Path

from prime_rl.utils.component_services import recovery_topology, trainer_rank_tasks
from prime_rl.utils.prepare_components import _unique_object
from prime_rl.utils.recovery_plan import (
    artifact,
    digest,
    need,
    science,
    trainer_receipt,
    trainer_receipts,
    validate_document,
)
from prime_rl.utils.rl_observation import emit, file_identity, read_journals

ENV = "PRIME_RL_PREPARED_RECOVERY"
LIMITS = [
    "In-flight rollouts and dispatcher buffers are discarded; work after the checkpoint may be replayed.",
    "Local declared source/data bytes are verified; inventory coverage and association with an environment are caller declared.",
    "Generated or remote data identity is caller attested unless retained local bytes are explicitly inventoried.",
    "Only trainer checkpoint RNG and TrainSource RNG are restored; other orchestrator RNG, vLLM sampling RNG and GPU determinism are not established.",
    "Orchestrator persisted telemetry retains its native save timing; it is not a complete recovered lifetime total.",
    "Hard node loss without every owned task's stopped lifecycle receipt is unsupported.",
    "This is not historical optimizer reconstruction, bitwise async replay or GPU numerical qualification.",
]


def inventory(path):
    from prime_rl.utils.run_prepared import inventory as native_inventory

    return native_inventory(path)


def observe_artifact(path):
    path = Path(path)
    need(
        path.is_absolute() and path == path.resolve() and not path.is_symlink(),
        "Recovery inputs require canonical paths",
    )
    value = (
        {"kind": "directory", "inventory": inventory(path)}
        if path.is_dir()
        else {"kind": "file", "pin": file_identity(path)}
    )
    artifact(value)
    return value


def check_artifact(value):
    artifact(value)
    path = value["inventory"]["directory"] if value["kind"] == "directory" else value["pin"]["path"]
    need(observe_artifact(path) == value, f"Recovery artifact changed: {path}")


def prepare_document(path):
    """Pin declared local roots, or revalidate an already sealed recovery document."""
    value = json.loads(Path(path).read_text(), object_pairs_hook=_unique_object)
    if set(value) == {"schema_version", "inputs", "restore"}:
        verify_document(value)
        return value
    need(
        set(value) == {"schema_version", "environments"} and value["schema_version"] == 1,
        "Expected recovery environment inventory declarations",
    )
    inputs = {}
    for name, entry in value["environments"].items():
        need(
            set(entry) == {"source_roots", "data_roots", "data_identity", "attestation"},
            "Unexpected recovery input declaration",
        )
        inputs[name] = {
            "sources": [observe_artifact(path) for path in entry["source_roots"]],
            "data": [observe_artifact(path) for path in entry["data_roots"]],
            "data_identity": entry["data_identity"],
            "attestation": entry["attestation"],
            "coverage": "caller_declared",
        }
    result = {"schema_version": 1, "inputs": inputs, "restore": None}
    verify_document(result)
    return result


def verify_document(document, *, _seen=()):
    validate_document(document)
    identity = digest(document)
    need(identity not in _seen, "Recovery source manifests form a cycle")
    for entry in document["inputs"].values():
        for item in entry["sources"] + entry["data"]:
            check_artifact(item)
    restore = document["restore"]
    if restore is not None:
        for key in ("trainer", "orchestrator"):
            check_artifact(restore[key]["artifact"])
        check_artifact(restore["rng"])
        if "judge_parent" in restore:
            check_artifact(restore["judge_parent"])
        for expected in [
            restore["source"]["report"],
            restore["source"]["handoff"],
            restore["source"]["launch"],
            *restore["lifecycles"],
        ]:
            need(file_identity(expected["path"]) == expected, "Recovery stopped-parent evidence changed")
        need(
            inventory(restore["source"]["journals"]["directory"]) == restore["source"]["journals"],
            "Recovery source journals changed",
        )
        need(
            _sealed_document(Path(restore["source"]["directory"]), restore["step"], _seen=(*_seen, identity))
            == document,
            "Recovery manifest differs from the stopped native source evidence",
        )
    return document


def context(config, role):
    if ENV not in os.environ:
        return None
    expected = json.loads(os.environ[ENV], object_pairs_hook=_unique_object)
    need(file_identity(expected["path"]) == expected, "Prepared recovery control changed")
    path = Path(expected["path"])
    output = path.parent / "run"
    if role == "orchestrator":
        output /= "run_default"
    need(
        config.output_dir == output and config.ckpt is not None and config.ckpt.resume_step is None,
        "Recovery requires its fresh prepared output and no ordinary resume_step",
    )
    document = verify_document(json.loads(path.read_text(), object_pairs_hook=_unique_object))
    return {"document": document, "sha256": digest(document), "pin": expected, "role": role}


def restore_step(recovery):
    return recovery["document"]["restore"]["step"] if recovery and recovery["document"]["restore"] else None


def capture_rng(device):
    import numpy as np
    import torch

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None,
    }


def rng_digest(value):
    selected = {
        "python": value["python"],
        "numpy": [value["numpy"][0], value["numpy"][1].tolist(), *value["numpy"][2:]],
        "torch": value["torch"].tolist(),
        "cuda": None if value["cuda"] is None else value["cuda"].tolist(),
    }
    return digest(selected)


def save_exclusive(path, payload, *, create_parent=True):
    """Publish a complete fsynced torch object without replacing an earlier save."""
    import torch

    path = Path(path)
    if create_parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".recovery-")
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return file_identity(path)


def optimizer_evidence(optimizer, scheduler, progress, step):
    import torch

    need(
        type(optimizer) is torch.optim.AdamW and bool(optimizer.state),
        "Recovery requires nonempty native AdamW state without offload",
    )
    steps = []
    for value in optimizer.state.values():
        need(set(value) >= {"step", "exp_avg", "exp_avg_sq"}, "Recovery optimizer state is incomplete")
        count = value["step"].item() if isinstance(value["step"], torch.Tensor) else value["step"]
        need(not isinstance(count, bool) and count == step, "Recovery optimizer state step differs")
        steps.append(int(count))
    need(progress.step == scheduler.last_epoch == step, "Recovery Progress or scheduler step differs")
    return {
        "progress": asdict(progress),
        "optimizer_state_count": len(steps),
        "optimizer_steps": sorted(set(steps)),
        "scheduler_last_epoch": scheduler.last_epoch,
        "scheduler_state_sha256": digest(scheduler.state_dict()),
        "param_groups_sha256": digest(optimizer.state_dict()["param_groups"]),
    }


def trainer_checkpoint_saved(recovery, path, optimizer, scheduler, progress, rng, device):
    if recovery is None:
        return
    verify_document(recovery["document"])
    evidence = optimizer_evidence(optimizer, scheduler, progress, progress.step)
    need(
        (Path(path) / ".metadata").is_file() and list(Path(path).glob("*.distcp")),
        "Recovery DCP checkpoint is incomplete",
    )
    import torch.distributed as dist

    rank, world_size = dist.get_rank(), dist.get_world_size()
    if rank == 0:
        (Path(path) / "rng").mkdir(exist_ok=False)
    dist.barrier()
    # DCP deduplicates Progress; packed token counters can differ by rank.
    state = {**rng, **({"progress": asdict(progress)} if world_size > 1 else {})}
    rng_pin = save_exclusive(Path(path) / "rng" / f"rank_{rank}.pt", state, create_parent=False)
    dist.barrier()
    dcp_complete(Path(path))
    emit(
        "trainer_recovery_checkpoint_saved",
        _durable=True,
        step=progress.step,
        rank=rank,
        world_size=world_size,
        recovery_sha256=recovery["sha256"],
        metadata=file_identity(Path(path) / ".metadata"),
        checkpoint_path=str(Path(path).resolve()),
        rng=rng_pin,
        rng_state_sha256=rng_digest(rng),
        device_index=torch_device_index(device),
        evidence=evidence,
        checkpoint=observe_artifact(path),
    )


def torch_device_index(device):
    import torch

    selected = torch.device(device)
    return selected.index if selected.type == "cuda" else None


def trainer_loaded(recovery, optimizer, scheduler, progress):
    if restore_step(recovery) is None:
        return None
    retained = recovery["document"]["restore"]
    import torch
    import torch.distributed as dist

    need(dist.get_world_size() == len(trainer_receipts(retained)), "Recovery trainer world size differs")
    saved = trainer_receipt(retained, dist.get_rank())
    need(progress.step == retained["step"], "Loaded DCP Progress has a different completed step")
    if dist.get_world_size() > 1:
        state = torch.load(saved["payload"]["rng"]["path"], weights_only=False, map_location="cpu")
        snapshot = state["progress"]
        need(
            snapshot == saved["payload"]["evidence"]["progress"]
            and set(snapshot) == set(asdict(progress))
            and snapshot["step"] == retained["step"],
            "Loaded rank-local Progress differs from sealed state",
        )
        for name, value in snapshot.items():
            setattr(progress, name, value)
    evidence = optimizer_evidence(optimizer, scheduler, progress, retained["step"])
    need(
        evidence == saved["payload"]["evidence"],
        "Loaded optimizer/scheduler/Progress differs from sealed state",
    )
    recovery["loaded"] = evidence
    return {
        "kind": "native_trainer_restored_checkpoint",
        "recovery_sha256": recovery["sha256"],
        "checkpoint_step": retained["step"],
        "source_receipt": saved["receipt"],
        "evidence": evidence,
    }


def restore_trainer_rng(recovery, device):
    import numpy as np
    import torch

    if restore_step(recovery) is None:
        return
    retained = recovery["document"]["restore"]
    verify_document(recovery["document"])
    rank, world_size = torch.distributed.get_rank(), torch.distributed.get_world_size()
    need(world_size == len(trainer_receipts(retained)), "Recovery trainer world size differs")
    receipt = trainer_receipt(retained, rank)
    saved = receipt["payload"]
    value = torch.load(saved["rng"]["path"], weights_only=False, map_location="cpu")
    need(
        torch_device_index(device) == saved["device_index"] and rng_digest(value) == saved["rng_state_sha256"],
        "Recovery RNG device or state identity differs",
    )
    need((value["cuda"] is not None) == (torch.device(device).type == "cuda"), "Recovery RNG device type differs")
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch"])
    if value["cuda"] is not None:
        torch.cuda.set_rng_state(value["cuda"], device)
    need(
        rng_digest(capture_rng(device)) == saved["rng_state_sha256"],
        "Checkpoint RNG did not restore at the loop boundary",
    )
    emit(
        "trainer_recovery_restored",
        _durable=True,
        recovery_sha256=recovery["sha256"],
        step=retained["step"],
        source_receipt=receipt["receipt"],
        evidence=recovery["loaded"],
        rng_state_sha256=saved["rng_state_sha256"],
        rank=rank,
        world_size=world_size,
    )


async def environment_info(recovery, envs):
    if recovery is None:
        return None
    verify_document(recovery["document"])
    result = {}
    for env in envs:
        value = (await env.env_client.info()).model_dump(mode="json")
        need(
            type(value["num_tasks"]) is int and value["num_tasks"] > 0 and value["num_tasks"] == env.num_tasks,
            "Recovery requires finite nonempty environments with stable task counts",
        )
        result[env.name] = value
    need(set(result) == set(recovery["document"]["inputs"]), "Recovery live environment roster differs")
    if restore_step(recovery) is not None:
        need(result == recovery["document"]["restore"]["env_info"], "Recovery environment info changed")
    emit("orchestrator_recovery_environment", _durable=True, recovery_sha256=recovery["sha256"], info=result)
    return result


def validate_train_source(source, state):
    from prime_rl.orchestrator.train_source import TRAIN_SOURCE_STATE_VERSION

    need(
        isinstance(state, dict)
        and set(state) == {"version", "seed", "rng_state", "cursors", "epochs", "num_tasks", "orders"}
        and state["version"] == TRAIN_SOURCE_STATE_VERSION
        and state["seed"] == source.seed,
        "Recovery TrainSource schema or seed differs",
    )
    for key in ("cursors", "epochs", "num_tasks", "orders"):
        need(set(state[key]) == set(source.env_names), "Recovery TrainSource environment roster differs")
    need(state["num_tasks"] == source.num_tasks, "Recovery TrainSource task counts differ")
    for name in source.env_names:
        size, order, cursor, epoch = (
            state["num_tasks"][name],
            state["orders"][name],
            state["cursors"][name],
            state["epochs"][name],
        )
        need(
            type(size) is int
            and size > 0
            and isinstance(order, list)
            and len(order) == len(set(order))
            and all(type(i) is int and 0 <= i < size for i in order)
            and type(cursor) is int
            and 0 <= cursor <= len(order)
            and type(epoch) is int
            and epoch >= 0,
            "Recovery TrainSource order, cursor or epoch is invalid",
        )
        expected = set(range(size)) if epoch > 0 else {row["task_idx"] for row in source.examples[name]}
        need(set(order) == expected, "Recovery TrainSource saved task subset differs")
    random.Random().setstate(state["rng_state"])


def orchestrator_saved(recovery, path, step, progress, train_source, info):
    verify_document(recovery["document"])
    need(
        progress.step in (step, step + 1)
        and set(info) == set(train_source["num_tasks"])
        and all(info[name]["num_tasks"] == count for name, count in train_source["num_tasks"].items()),
        "Orchestrator recovery checkpoint environment counts or progress differ",
    )
    emit(
        "orchestrator_recovery_checkpoint_saved",
        _durable=True,
        recovery_sha256=recovery["sha256"],
        step=step,
        state_file=file_identity(path),
        progress=asdict(progress),
        train_source_sha256=digest(train_source),
        env_info=info,
        progress_semantics="next_step" if progress.step == step + 1 else "completed_final_step",
        telemetry="native_pre_increment_snapshot",
    )


def orchestrator_restored(recovery, source, state, progress):
    retained = recovery["document"]["restore"]
    validate_train_source(source, state)
    expected = retained["orchestrator"]["receipt"]["payload"]
    need(
        digest(state) == expected["train_source_sha256"] and asdict(progress) == expected["progress"],
        "Loaded orchestrator checkpoint differs from the sealed state",
    )
    source.load_state_dict(state)
    need(source.state_dict() == state, "Recovery TrainSource did not restore exactly")
    verify_document(recovery["document"])
    emit(
        "orchestrator_recovery_restored",
        _durable=True,
        recovery_sha256=recovery["sha256"],
        step=retained["step"],
        source_receipt=retained["orchestrator"]["receipt"]["receipt"],
        progress=asdict(progress),
        train_source_sha256=digest(state),
    )


def first_step(configured):
    recovery = configured.get("recovery")
    return recovery["restore"]["step"] + 1 if recovery and recovery["restore"] else 1


def join_recovery(rows, configured):
    document = configured.get("recovery")
    restored = [row for row in rows if row["event"] in {"trainer_recovery_restored", "orchestrator_recovery_restored"}]
    if document is None:
        need(not restored, "Unauthored recovery restore receipts")
        return None
    verify_document(document)
    if document["restore"] is None:
        need(not restored, "Fresh capture attempt has unexpected restore receipts")
        return {"mode": "capture", "input_identity": document["inputs"], "limits": LIMITS}
    retained = document["restore"]
    ranks = configured["trainer_ranks"]
    trainer_rows = [row for row in restored if row["event"] == "trainer_recovery_restored"]
    orchestrator_rows = [row for row in restored if row["event"] == "orchestrator_recovery_restored"]
    need(
        len(trainer_rows) == len(ranks) == len(trainer_receipts(retained))
        and sorted(row["payload"]["rank"] for row in trainer_rows) == ranks
        and len({(row["host"], row["pid"]) for row in trainer_rows}) == len(ranks)
        and len(orchestrator_rows) == 1,
        "Recovery lacks exactly one restore receipt per trainer rank and orchestrator",
    )
    trainer = next(row for row in trainer_rows if row["payload"]["rank"] == 0)
    transfers = sorted((row for row in rows if row["event"] == "trainer_transfer"), key=lambda row: row["sequence"])
    need(
        transfers and transfers[0]["payload"]["step"] == retained["step"],
        "Recovery startup transfer must send the retained policy step",
    )
    for row in transfers:
        descriptor = row["payload"]["transfer"]["descriptor"]
        need(
            (row["host"], row["pid"]) == (trainer["host"], trainer["pid"])
            and row["sequence"] > trainer["sequence"]
            and descriptor["optimizer_steps_completed"] == descriptor["step"] - retained["step"],
            "Recovery transfer owner or absolute step differs from its new-attempt optimizer count",
        )
    for row in restored:
        role = row["event"].split("_")[0]
        payload = row["payload"]
        saved = trainer_receipt(retained, payload["rank"]) if role == "trainer" else retained[role]["receipt"]
        need(
            payload["step"] == retained["step"]
            and payload["recovery_sha256"] == digest(document)
            and payload["source_receipt"] == saved["receipt"],
            "Recovery receipt binds a different source",
        )
        if role == "trainer":
            need(
                payload["world_size"] == len(ranks)
                and payload["evidence"] == saved["payload"]["evidence"]
                and payload["rng_state_sha256"] == saved["payload"]["rng_state_sha256"],
                "Trainer restore evidence differs",
            )
            updates = [
                item
                for item in rows
                if item["event"] == "prepared_trainer_optimizer_step" and item["payload"]["rank"] == payload["rank"]
            ]
            need(
                updates
                and all(
                    (item["host"], item["pid"]) == (row["host"], row["pid"]) and item["sequence"] > row["sequence"]
                    for item in updates
                ),
                "Trainer updates preceded restore or belong to another process",
            )
        else:
            need(
                payload["progress"] == retained[role]["receipt"]["payload"]["progress"]
                and payload["train_source_sha256"] == retained[role]["receipt"]["payload"]["train_source_sha256"],
                "Orchestrator restore evidence differs",
            )
            shipped = [item for item in rows if item["event"] == "batch_sent"]
            need(
                shipped
                and all(
                    (item["host"], item["pid"]) == (row["host"], row["pid"]) and item["sequence"] > row["sequence"]
                    for item in shipped
                ),
                "Orchestrator shipped work before restore or from another process",
            )
    return {
        "mode": "restored",
        "step": retained["step"],
        "manifest_sha256": digest(document),
        "restore_receipts": [row["receipt"] for row in restored],
        "input_identity": document["inputs"],
        "limits": LIMITS,
    }


def dcp_complete(path):
    """Check full-state keys and each metadata-referenced storage extent."""
    from torch.distributed.checkpoint import FileSystemReader

    metadata = FileSystemReader(path).read_metadata()
    keys = metadata.state_dict_metadata
    need(
        all(
            any(key.startswith(prefix) for key in keys)
            for prefix in ("app.model.", "app.optimizers.", "app.scheduler.", "app.progress.")
        ),
        "DCP full-state metadata is incomplete",
    )
    need(bool(metadata.storage_data), "DCP storage metadata is empty")
    for item in metadata.storage_data.values():
        relative = Path(item.relative_path)
        need(not relative.is_absolute() and ".." not in relative.parts, "DCP shard path escapes checkpoint")
        shard = path / relative
        need(
            shard.is_file()
            and not shard.is_symlink()
            and type(item.offset) is int
            and item.offset >= 0
            and type(item.length) is int
            and item.length > 0
            and shard.stat().st_size >= item.offset + item.length,
            "DCP metadata references absent or truncated storage",
        )


def _sealed_document(directory, step, *, _seen=()):
    from prime_rl.utils.component_plan import decode_plan, producer_context
    from prime_rl.utils.run_prepared import source_inventory
    from prime_rl.utils.run_prepared_components import commands, input_binding, validate_preflights

    directory = Path(directory)
    need(
        directory.is_absolute() and directory == directory.resolve() and type(step) is int and step >= 1,
        "Choose an explicit step and canonical source directory",
    )
    report = json.loads((directory / "run-completion.json").read_text())
    handoff = json.loads((directory / "handoff.json").read_text())
    need(
        report["status"] in {"incomplete", "failed"} and report["observation_id"],
        "Recovery source must be an interrupted owned attempt",
    )
    need(
        report["prepared"]["handoff"] == file_identity(directory / "handoff.json")
        and report["plan"] == handoff["plan"],
        "Recovery source preparation differs",
    )
    files = {name: (directory / name).read_bytes() for name in handoff["files"]}
    need(
        decode_plan(handoff, files, directory, expected_producer=producer_context(), require_parent=True)
        == report["plan"],
        "Recovery source prepared bytes changed",
    )
    need(
        json.loads(files["parent.json"]) == report["parent"] == inventory(report["parent"]["directory"]),
        "Recovery parent bytes changed",
    )
    document = verify_document(json.loads(files["recovery.json"]), _seen=_seen)
    need(digest(document) == report["plan"]["recovery"]["sha256"], "Recovery capability differs from source plan")
    need(
        report["source"]["content_sha256"] == source_inventory()["content_sha256"],
        "Recovery requires the exact native source",
    )
    plan = report["plan"]
    judge_parent = None
    if "judge" in plan:
        judge_parent = observe_artifact(plan["judge"]["model"])
        need(
            judge_parent["inventory"] == json.loads(files["judge-parent.json"]) == report["judge_parent"],
            "Recovery frozen judge parent bytes changed",
        )
    need(plan["max_steps"] - step >= 3, "Recovery needs at least three remaining NCCL updates")
    launch_path = directory / "component-execution/launch.json"
    need(report["launch"] == file_identity(launch_path), "Recovery source launch changed")
    launch = json.loads(launch_path.read_text())
    need(
        launch["binding"] == input_binding(report)
        and launch["observation_id"] == report["observation_id"]
        and len(launch["tasks"]) == plan["nodes"],
        "Recovery launch roster differs",
    )
    bootstrap_path = directory / "component-execution/bootstrap.json"
    need(report["bootstrap"] == file_identity(bootstrap_path), "Recovery source bootstrap changed")
    bootstrap = json.loads(bootstrap_path.read_text())
    need(
        bootstrap["binding"] == input_binding(report)
        and bootstrap["observation_id"] == report["observation_id"]
        and launch["step"] == bootstrap["step"],
        "Recovery source step identity differs",
    )
    task_root = directory / "component-execution/tasks"
    need(
        {path.name for path in task_root.iterdir()} == {str(task) for task in range(plan["nodes"])},
        "Recovery source task directory roster differs",
    )
    preflights = {
        task: json.loads((task_root / str(task) / "preflight.json").read_text()) for task in range(plan["nodes"])
    }
    validate_preflights(preflights, bootstrap, plan)
    lifecycles, owners, trainer_tasks = [], {}, {}
    for task in range(plan["nodes"]):
        root = directory / "component-execution/tasks" / str(task)
        path = root / "lifecycle.json"
        lifecycle = json.loads(path.read_text())
        preflight = json.loads((root / "preflight.json").read_text())
        placement = launch["tasks"][task]
        expected_commands = commands(
            directory,
            plan,
            task,
            preflight["runtime"]["python_executable"],
            launch["rdzv_endpoint"],
            report["observation_id"],
        )
        need(
            lifecycle["task"] == task
            and lifecycle["observation_id"] == report["observation_id"]
            and lifecycle["preflight"] == file_identity(root / "preflight.json")
            and lifecycle["binding"] == preflight["binding"] == input_binding(report)
            and placement["preflight"] == lifecycle["preflight"]
            and placement["hostname"] == preflight["scheduler"]["hostname"]
            and placement["task"] == task
            and placement["commands"] == expected_commands
            and lifecycle["binding"]["prepared_handoff_sha256"] == report["prepared"]["handoff"]["sha256"]
            and lifecycle["binding"]["source_content_sha256"] == report["source"]["content_sha256"],
            "Recovery lifecycle identity differs",
        )
        need(
            lifecycle["components"] and set(lifecycle["components"]) == set(expected_commands),
            "Recovery lifecycle roster is incomplete",
        )
        for name, component in lifecycle["components"].items():
            need(
                component["owned_processes_stopped"] is True
                and component["cleanup_error"] is None
                and component["command"] == expected_commands[name],
                "Recovery source processes lack clean stopped ownership",
            )
            if name in {"trainer", "orchestrator"}:
                processes = {(preflight["scheduler"]["hostname"], int(pid)) for pid in component["owned_processes"]}
                owners.setdefault(name, set()).update(processes)
                if name == "trainer":
                    trainer_tasks[task] = processes
        lifecycles.append(file_identity(path))
    rows = read_journals(report["observation_directory"], allow_incomplete=True)
    saved = {}
    for role in ("trainer", "orchestrator"):
        selected = [
            row
            for row in rows
            if row["event"] == role + "_recovery_checkpoint_saved" and row["payload"]["step"] == step
        ]
        count = plan["trainer_world_size"] if role == "trainer" else 1
        need(len(selected) == count, f"Recovery needs exactly {count} committed {role} checkpoint receipts")
        for row in selected:
            need(
                row["observation_id"] == report["observation_id"]
                and (row["host"], row["pid"]) in owners[role]
                and row["payload"]["recovery_sha256"] == digest(document),
                "Recovery checkpoint belongs to another source process",
            )
        saved[role] = sorted(selected, key=lambda row: row["payload"].get("rank", 0))
    rank_receipts = saved["trainer"]
    need(
        [row["payload"]["rank"] for row in rank_receipts] == list(range(plan["trainer_world_size"]))
        and len({(row["host"], row["pid"]) for row in rank_receipts}) == len(rank_receipts),
        "Recovery trainer rank roster is incomplete or duplicated",
    )
    saved = {role: selected[0] for role, selected in saved.items()}
    trainer, orchestrator = saved["trainer"]["payload"], saved["orchestrator"]["payload"]
    trainer_path = directory / "run/checkpoints" / f"step_{step}" / "trainer"
    orchestrator_path = directory / "run/run_default/checkpoints" / f"step_{step}" / "orchestrator/progress.pt"
    need(
        trainer["checkpoint_path"] == str(trainer_path)
        and trainer["metadata"] == file_identity(trainer_path / ".metadata")
        and trainer["checkpoint"] == observe_artifact(trainer_path)
        and trainer["rank"] == 0
        and trainer["world_size"] == plan["trainer_world_size"]
        and orchestrator["state_file"] == file_identity(orchestrator_path)
        and trainer["rng"] == file_identity(trainer_path / "rng/rank_0.pt"),
        "Recovery checkpoint commitment changed",
    )
    need(
        orchestrator["progress_semantics"] == "next_step"
        and orchestrator["progress"]["step"] == step + 1
        and trainer["evidence"]["progress"]["step"] == trainer["evidence"]["scheduler_last_epoch"] == step
        and trainer["evidence"]["optimizer_steps"] == [step]
        and trainer["evidence"]["optimizer_state_count"] > 0,
        "Recovery checkpoint counters do not identify a complete interval",
    )
    import torch

    dcp_complete(trainer_path)
    payload = torch.load(orchestrator_path, weights_only=False, map_location="cpu")
    need(
        asdict(payload["progress"]) == orchestrator["progress"]
        and digest(payload["train_source"]) == orchestrator["train_source_sha256"],
        "Persisted orchestrator state differs from receipt",
    )
    for row in rank_receipts:
        value = row["payload"]
        rank = value["rank"]
        need(
            (row["host"], row["pid"]) in trainer_tasks[trainer_rank_tasks(plan)[rank]]
            and value["world_size"] == plan["trainer_world_size"]
            and value["checkpoint_path"] == trainer["checkpoint_path"]
            and value["metadata"] == trainer["metadata"]
            and value["checkpoint"] == trainer["checkpoint"]
            and value["rng"] == file_identity(trainer_path / "rng" / f"rank_{rank}.pt"),
            "Recovery trainer rank commitment differs",
        )
        evidence = value["evidence"]
        need(
            evidence["optimizer_steps"] == [step]
            and evidence["optimizer_state_count"] > 0
            and evidence["progress"]["step"] == step
            and all(
                evidence[key] == trainer["evidence"][key]
                for key in ("scheduler_last_epoch", "scheduler_state_sha256", "param_groups_sha256")
            ),
            "Recovery trainer rank counters or optimizer/scheduler identity differs",
        )
        state = torch.load(value["rng"]["path"], weights_only=False, map_location="cpu")
        if len(rank_receipts) > 1:
            need(state["progress"] == evidence["progress"], "Persisted rank-local Progress differs from receipt")
        need(
            rng_digest(state) == value["rng_state_sha256"],
            "Persisted rank RNG differs from receipt",
        )
    effective = {
        name: tomllib.loads((directory / (name + ".effective.toml")).read_text())
        for name in ("trainer", "orchestrator", "inference", "deployment", *(["judge"] if judge_parent else []))
    }
    interval = effective["trainer"]["ckpt"]["interval"]
    need(type(interval) is int and step % interval == 0, "Recovery step is not a checkpoint interval")
    result = {
        "schema_version": 1,
        "inputs": copy.deepcopy(document["inputs"]),
        "restore": {
            "schema_version": 1,
            "step": step,
            "source": {
                "directory": str(directory),
                "observation_id": report["observation_id"],
                "report": file_identity(directory / "run-completion.json"),
                "handoff": file_identity(directory / "handoff.json"),
                "native_source_sha256": report["source"]["content_sha256"],
                "runtime": report["runtime"],
                "journals": inventory(report["observation_directory"]),
                "launch": file_identity(launch_path),
            },
            "trainer": {"artifact": observe_artifact(trainer_path), "receipt": saved["trainer"]},
            "orchestrator": {"artifact": observe_artifact(orchestrator_path), "receipt": saved["orchestrator"]},
            "rng": {"kind": "file", "pin": trainer["rng"]},
            "inputs": copy.deepcopy(document["inputs"]),
            "science": science(effective),
            "env_info": orchestrator["env_info"],
            "lifecycles": lifecycles,
            "limits": LIMITS,
        },
    }
    if len(rank_receipts) > 1:
        result["restore"]["trainer"]["rank_receipts"] = rank_receipts
        result["restore"]["rng"] = observe_artifact(trainer_path / "rng")
    if judge_parent is not None:
        result["restore"]["judge_parent"] = judge_parent
    if (topology := recovery_topology(plan)) is not None:
        result["restore"]["topology"] = topology
    validate_document(result)
    return result


def seal(directory, step, output):
    """Seal a complete interval from a stopped owned attempt without changing it."""
    from prime_rl.utils.nccl_observation import write_record

    output = Path(output).absolute()
    need(not output.exists() and not output.is_symlink(), "Choose a new seal output")
    result = _sealed_document(directory, step)
    write_record(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    seal(args.directory, args.step, args.output)
    print(json.dumps({"recovery": file_identity(args.output), "status": "sealed_unqualified"}))


if __name__ == "__main__":
    main()
