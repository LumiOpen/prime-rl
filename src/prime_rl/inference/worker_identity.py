"""Read-only serving-worker observations; no weight, reload or numerical claims."""

import hashlib
import os
import re
import socket
from pathlib import Path

from prime_rl.utils.device_visibility import physical_gpu_ids


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def validate_nonce(nonce):
    _need(isinstance(nonce, str) and re.fullmatch(r"[0-9a-f]{32}", nonce), "Use a fresh 32-hex identity nonce")


def observe_worker(worker, nonce):
    """Execute inside the actual initialized vLLM GPU worker."""
    import torch
    from vllm.distributed import get_tp_group

    validate_nonce(nonce)
    current = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(current)
    group = get_tp_group()
    selectors = {
        name: os.environ[name]
        for name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
        if name in os.environ
    }
    uuid = getattr(props, "uuid", None)
    return {
        "schema_version": 1,
        "producer": {
            "path": str(Path(__file__).resolve()),
            "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "nonce": nonce,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "pid_start_ticks": int(Path("/proc/self/stat").read_text().rsplit(") ", 1)[1].split()[19]),
        "rank": torch.distributed.get_rank(),
        "world_size": torch.distributed.get_world_size(),
        "tp_rank": group.rank_in_group,
        "tp_world_size": group.world_size,
        "worker_rank": worker.rank,
        "worker_local_rank": worker.local_rank,
        "worker_device_index": worker.device.index,
        "current_device": current,
        "visible_devices": torch.cuda.device_count(),
        "rocm": bool(torch.version.hip),
        "selectors": selectors,
        "device": {
            "name": props.name,
            "uuid": None if uuid is None else str(uuid),
            "gcn_arch": getattr(props, "gcnArchName", None),
            "total_memory": props.total_memory,
        },
        "model_dtype": str(worker.vllm_config.model_config.dtype),
        "additional_config": worker.vllm_config.additional_config,
    }


def validate_workers(rows, *, nonce, assigned, owners, hostname):
    """Join one local DP1/PP1 TP group to owned processes and numeric selectors.

    Selector ordinals are a derived mapping, not independently queried physical
    identity. Available device UUIDs are observed by torch; absent UUIDs stay null.
    """
    validate_nonce(nonce)
    _need(
        isinstance(assigned, list)
        and assigned
        and all(type(value) is int and value >= 0 for value in assigned)
        and len(set(assigned)) == len(assigned),
        "Expected distinct assigned GPU ordinals",
    )
    count = len(assigned)
    _need(isinstance(rows, list) and len(rows) == count, "Worker population differs from assigned TP group")
    ranks, devices, processes, uuids = set(), set(), set(), []
    for row in rows:
        _need(
            type(row["schema_version"]) is int and row["schema_version"] == 1 and row["nonce"] == nonce,
            "Worker identity nonce/schema differs",
        )
        _need(row["hostname"] == hostname, "Worker hostname differs from owned local host")
        integers = (
            "pid",
            "pid_start_ticks",
            "rank",
            "world_size",
            "tp_rank",
            "tp_world_size",
            "worker_rank",
            "worker_local_rank",
            "worker_device_index",
            "current_device",
            "visible_devices",
        )
        _need(all(type(row[key]) is int for key in integers), "Worker identity requires integer runtime facts")
        pid = row["pid"]
        _need(
            pid > 0 and row["pid_start_ticks"] > 0 and owners.get(pid) == row["pid_start_ticks"],
            "Worker process is not owned or its lifetime changed",
        )
        _need(
            row["world_size"] == row["tp_world_size"] == row["visible_devices"] == count,
            "Observed world/device counts differ from local TP group",
        )
        _need(
            row["rank"] == row["worker_rank"] == row["tp_rank"] and 0 <= row["rank"] < count,
            "Observed worker and tensor ranks differ",
        )
        device = row["current_device"]
        _need(
            device == row["worker_device_index"] == row["worker_local_rank"] and 0 <= device < count,
            "Observed current/worker/local device indices differ",
        )
        _need(
            type(row["rocm"]) is bool and physical_gpu_ids(row["selectors"], rocm=row["rocm"]) == assigned,
            "Worker selectors differ from assigned physical ordinal mapping",
        )
        ranks.add(row["tp_rank"])
        devices.add(device)
        processes.add(pid)
        uuid = row["device"]["uuid"]
        _need(uuid is None or isinstance(uuid, str) and bool(uuid), "Invalid observed device UUID")
        if uuid is not None:
            uuids.append(uuid)
    _need(
        ranks == devices == set(range(count)) and len(processes) == count,
        "Missing or duplicate worker rank/device/process",
    )
    _need(len(uuids) == len(set(uuids)), "Workers reported duplicate observed device UUIDs")
    return {
        "worker_count": count,
        "observed_tp_ranks": sorted(ranks),
        "observed_current_devices": sorted(devices),
        "selector_derived_physical_ordinals": assigned,
        "all_device_uuids_observed": len(uuids) == count,
        "scope": "Owned initialized worker topology and current logical devices; selector ordinals are not independent physical-device attestation. No resident-weight or numerical qualification.",
    }
