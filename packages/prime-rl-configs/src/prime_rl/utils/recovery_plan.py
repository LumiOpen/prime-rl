"""Pure preparation checks for explicit fixed-roster checkpoint recovery."""

import copy
import hashlib
import json
from pathlib import Path

from prime_rl.utils.component_services import recovery_topology, trainer_rank_tasks


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def science(effective):
    """Only attempt paths and network placement may differ across recovery."""
    result = copy.deepcopy(effective)
    for name, config in result.items():
        config.pop("output_dir", None)
        if name in {"trainer", "orchestrator"}:
            for key in ("host", "port"):
                config.get("weight_broadcast", {}).pop(key, None)
        if name == "orchestrator":
            for key in ("base_url", "admin_base_url"):
                config["model"]["client"].pop(key, None)
            if "judge" in result:
                for env in config["train"]["env"]:
                    if env["id"] == "rubric-judge-env" and env["args"].get("custom_rm") is True:
                        env["args"].pop("rm_server_url", None)
        if name in {"inference", "judge"}:
            for key in ("host", "port"):
                config.get("server", {}).pop(key, None)
        for key in ("NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME"):
            config.get("env_vars", {}).pop(key, None)
    return result


def artifact(record):
    need(isinstance(record, dict) and record.get("kind") in {"file", "directory"}, "Invalid recovery artifact")
    if record["kind"] == "file":
        need(set(record) == {"kind", "pin"}, "Unexpected recovery file fields")
        value = record["pin"]
        need(set(value) == {"path", "sha256", "bytes"}, "Invalid recovery file pin")
        path = value["path"]
        rows = {Path(path).name: {key: value[key] for key in ("sha256", "bytes")}}
    else:
        need(set(record) == {"kind", "inventory"}, "Unexpected recovery directory fields")
        value = record["inventory"]
        need(set(value) == {"directory", "files", "content_sha256"}, "Invalid recovery inventory")
        path, rows = value["directory"], value["files"]
        need(value["content_sha256"] == digest(rows), "Recovery inventory digest differs")
    need(
        isinstance(path, str) and Path(path).is_absolute() and ".." not in Path(path).parts,
        "Recovery artifact must be absolute",
    )
    need(isinstance(rows, dict) and rows, "Recovery artifact is empty")
    for name, value in rows.items():
        need(not Path(name).is_absolute() and ".." not in Path(name).parts, "Unsafe recovery artifact member")
        need(
            set(value) == {"sha256", "bytes"}
            and isinstance(value["sha256"], str)
            and len(value["sha256"]) == 64
            and all(c in "0123456789abcdef" for c in value["sha256"])
            and type(value["bytes"]) is int
            and value["bytes"] >= 0,
            "Invalid recovery artifact digest or size",
        )


def validate_inputs(inputs, names):
    need(isinstance(inputs, dict) and set(inputs) == set(names), "Recovery input environment roster differs")
    for value in inputs.values():
        need(
            isinstance(value, dict)
            and set(value) == {"sources", "data", "data_identity", "coverage", "attestation"}
            and value["coverage"] == "caller_declared"
            and value["data_identity"] in {"verified_local_bytes", "caller_attested"}
            and isinstance(value["attestation"], str)
            and value["attestation"].strip()
            and isinstance(value["sources"], list)
            and value["sources"]
            and isinstance(value["data"], list),
            "Recovery requires explicit source/data inventories and coverage attestation",
        )
        need(
            value["data_identity"] != "verified_local_bytes" or value["data"],
            "Verified local data requires actual artifacts",
        )
        for entry in value["sources"] + value["data"]:
            artifact(entry)


def trainer_receipts(restore):
    trainer = restore["trainer"]
    return trainer.get("rank_receipts", [trainer["receipt"]])


def trainer_receipt(restore, rank):
    if "rank_receipts" not in restore["trainer"]:
        need(rank == 0, "Recovery lacks this trainer rank")
        return restore["trainer"]["receipt"]
    selected = [row for row in trainer_receipts(restore) if row["payload"]["rank"] == rank]
    need(len(selected) == 1, "Recovery lacks exactly one checkpoint for this trainer rank")
    return selected[0]


def validate_document(record):
    need(
        isinstance(record, dict)
        and set(record) == {"schema_version", "inputs", "restore"}
        and type(record["schema_version"]) is int
        and record["schema_version"] == 1,
        "Expected explicit native recovery input schema 1",
    )
    validate_inputs(record["inputs"], record["inputs"])
    restore = record["restore"]
    if restore is None:
        return
    need(
        isinstance(restore, dict)
        and set(restore) - {"judge_parent", "topology"}
        == {
            "schema_version",
            "step",
            "source",
            "trainer",
            "orchestrator",
            "rng",
            "inputs",
            "science",
            "env_info",
            "lifecycles",
            "limits",
        }
        and type(restore["schema_version"]) is int
        and restore["schema_version"] == 1
        and type(restore["step"]) is int
        and restore["step"] >= 1,
        "Invalid sealed recovery manifest",
    )
    need(restore["inputs"] == record["inputs"], "Recovery sealed input identity differs")
    colocated = restore["science"]["deployment"]["type"] == "single_node"
    need(("topology" in restore) == colocated, "Single-node recovery requires its explicit topology")
    if colocated:
        need(
            isinstance(restore["topology"], dict) and restore["topology"].get("layout") == "single_node",
            "Invalid single-node recovery topology",
        )
    for role, kind in (("trainer", "directory"), ("orchestrator", "file")):
        value = restore[role]
        need(
            isinstance(value, dict)
            and set(value) - ({"rank_receipts"} if role == "trainer" else set()) == {"artifact", "receipt"},
            "Invalid recovery role manifest",
        )
        artifact(value["artifact"])
        need(value["artifact"]["kind"] == kind, "Wrong recovery checkpoint artifact type")
        row = value["receipt"]
        need(
            isinstance(row, dict)
            and row.get("event") == role + "_recovery_checkpoint_saved"
            and row.get("receipt") == digest({key: item for key, item in row.items() if key != "receipt"})
            and row["payload"]["step"] == restore["step"],
            "Invalid recovery checkpoint receipt",
        )
    ranks = trainer_receipts(restore)
    need(isinstance(ranks, list) and ranks, "Recovery trainer rank roster is empty")
    need(
        [row["payload"]["rank"] for row in ranks] == list(range(len(ranks)))
        and len({(row["host"], row["pid"]) for row in ranks}) == len(ranks)
        and ranks[0] == restore["trainer"]["receipt"],
        "Recovery trainer rank roster is incomplete, duplicated or unordered",
    )
    for row in ranks:
        need(
            row.get("event") == "trainer_recovery_checkpoint_saved"
            and row.get("receipt") == digest({key: item for key, item in row.items() if key != "receipt"})
            and row["payload"]["step"] == restore["step"]
            and row["payload"]["world_size"] == len(ranks)
            and row["payload"]["checkpoint"] == restore["trainer"]["artifact"],
            "Invalid recovery trainer rank receipt",
        )
    artifact(restore["rng"])
    need(
        restore["rng"]["kind"] == ("file" if len(ranks) == 1 else "directory"),
        "Recovery RNG artifact differs from the trainer rank roster",
    )
    if "judge_parent" in restore:
        artifact(restore["judge_parent"])
        need(restore["judge_parent"]["kind"] == "directory", "Recovery judge needs pinned parent bytes")
    source = restore["source"]
    need(
        isinstance(source, dict)
        and set(source)
        == {
            "directory",
            "observation_id",
            "report",
            "handoff",
            "native_source_sha256",
            "runtime",
            "journals",
            "launch",
        },
        "Invalid recovery stopped source",
    )
    for value in [source["report"], source["handoff"], source["launch"], *restore["lifecycles"]]:
        artifact({"kind": "file", "pin": value})
    artifact({"kind": "directory", "inventory": source["journals"]})
    need(
        isinstance(restore["env_info"], dict) and set(restore["env_info"]) == set(record["inputs"]),
        "Recovery finite environment info roster differs",
    )
    for value in restore["env_info"].values():
        need(
            isinstance(value, dict) and type(value.get("num_tasks")) is int and value["num_tasks"] > 0,
            "Recovery requires finite nonempty environments",
        )


def validate_recovery(record, configs, effective, plan):
    validate_document(record)
    train, orch = configs["trainer"], configs["orchestrator"]
    need(
        len(trainer_rank_tasks(plan)) == plan["trainer_world_size"]
        and (
            recovery_topology(plan) is not None
            or plan["trainer_world_size"] == plan["trainer_nodes"] * plan["gpus_per_node"]
        )
        and train.native_bf16 is not None
        and "nccl" in plan
        and train.optim.type == "adamw"
        and not train.model.optim_cpu_offload,
        "Recovery requires fixed native BF16 AdamW trainer ranks without CPU offload and NCCL",
    )
    need(
        train.ckpt is not None
        and orch.ckpt is not None
        and train.ckpt.resume_step is orch.ckpt.resume_step is None
        and not any(
            getattr(train.ckpt, key) for key in ("skip_optimizer", "skip_scheduler", "skip_progress", "skip_dataloader")
        )
        and not orch.ckpt.skip_progress
        and train.ckpt.keep_last is train.ckpt.keep_interval is orch.ckpt.keep_last is orch.ckpt.keep_interval is None
        and train.ckpt.interval is not None
        and train.ckpt.interval == orch.ckpt.interval,
        "Recovery requires matched explicit checkpoint intervals, no resume_step, skip flags or retention",
    )
    need(
        orch.eval is None and all(env.address is None for env in orch.train.env),
        "Recovery requires owned finite training environments and no evaluation",
    )
    validate_inputs(record["inputs"], [env.resolved_name for env in orch.train.env])
    restore = record["restore"]
    if restore is not None:
        step = restore["step"]
        need(
            len(trainer_receipts(restore)) == plan["trainer_world_size"]
            and ("judge_parent" in restore) == ("judge" in plan),
            "Recovery trainer or judge roster changed",
        )
        need(
            type(step) is int and step >= 1 and step % train.ckpt.interval == 0 and plan["max_steps"] - step >= 3,
            "Recovery needs an explicit completed interval and at least three remaining NCCL updates",
        )
        need(
            restore["inputs"] == record["inputs"] and restore["science"] == science(effective),
            "Recovery science or input identity changed outside allowed attempt placement",
        )
        need(restore.get("topology") == recovery_topology(plan), "Recovery component topology changed")
    return {"sha256": digest(record), "resume_step": None if restore is None else restore["step"]}
