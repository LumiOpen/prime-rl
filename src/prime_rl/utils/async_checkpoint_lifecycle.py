"""Owned-process and terminal-evidence primitives for native async diagnostics."""

import hashlib
import importlib.metadata
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from prime_rl.utils.checkpoint_observation import pin as file_pin


def require(value, message):
    if not value:
        raise ValueError(message)


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class Interrupted(RuntimeError):
    pass


def cpu_environment(inherited):
    environment = dict(inherited)
    for key in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        environment[key] = "-1"
    return environment


def start_owned(role, argv, environment, cwd, output, receipts, entries, owner_type):
    marker = str(uuid.uuid4())
    environment = {**environment, "PRIME_RL_SUPERVISOR_ID": marker}
    owner = owner_type(None, marker)
    receipt = {
        "role": role,
        "argv": argv,
        "pid": None,
        "started_unix": time.time(),
        "owned_processes_stopped": False,
        "device_environment": {
            key: environment.get(key)
            for key in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
        },
    }
    entry = [None, receipt, owner]
    entries.append(entry)
    receipts.append(receipt)
    signals = (signal.SIGALRM, signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    previous = {sig: signal.getsignal(sig) for sig in signals}
    pending = []

    def defer(sig, frame):
        pending.append((sig, frame))

    try:
        for sig in signals:
            signal.signal(sig, defer)
        with (output / f"{role}.log").open("x") as log:
            process = subprocess.Popen(
                argv, env=environment, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            entry[0] = process
            owner.root_pid = process.pid
            receipt["pid"] = process.pid
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if pending:
            sig, frame = pending[0]
            handler = previous[sig]
            if callable(handler):
                handler(sig, frame)
            elif handler == signal.SIG_DFL:
                raise Interrupted(f"Signal {sig} during spawn")
    owner.refresh()
    return entry


def owns_listener(owner, port):
    inodes = set()
    for name in ("tcp", "tcp6"):
        for line in Path("/proc/net", name).read_text().splitlines()[1:]:
            fields = line.split()
            if fields[3] == "0A" and int(fields[1].rsplit(":", 1)[1], 16) == port:
                inodes.add(f"socket:[{fields[9]}]")
    for pid in owner.refresh():
        for descriptor in Path(f"/proc/{pid}/fd").glob("*"):
            try:
                if os.readlink(descriptor) in inodes:
                    return True
            except FileNotFoundError:
                continue
    return False


def orchestrator_terminal(log):
    """Require orderly native teardown; an exit-zero timeout is insufficient."""
    lines = log.splitlines()
    require(
        not any(
            "Orchestrator interrupted after " in line or "Orchestrator cleanup complete (forced)." in line
            for line in lines
        ),
        "Native orchestrator main loop was interrupted",
    )
    loop = [(number, line) for number, line in enumerate(lines, 1) if "Orchestrator step loop done in " in line]
    require(len(loop) == 1, "Missing unique clean native orchestrator step-loop completion")
    orderly = [(number, line) for number, line in enumerate(lines, 1) if "Orchestrator finished." in line]
    require(
        not any("Orchestrator shutdown did not complete within " in line for line in lines),
        "Native orchestrator teardown timed out",
    )
    require(len(orderly) == 1, "Missing unique native orchestrator terminal shutdown evidence")
    terminal = orderly[0]
    require(terminal[0] > loop[0][0], "Native orchestrator shutdown precedes its step-loop completion")
    return {
        "mode": "native_orderly_exit_with_supervised_owned_cleanup",
        "native_teardown_completed": True,
        "step_loop": {"log_line": loop[0][0], "native_log": loop[0][1]},
        "shutdown": {"log_line": terminal[0], "native_log": terminal[1]},
    }


def check_entries(entries, terminal_roles, output, stop):
    complete = set()
    for process, receipt, owner in entries:
        active = owner.refresh()
        code = process.poll()
        if code is None:
            continue
        receipt.setdefault("exited_unix", time.time())
        require(receipt["role"] in terminal_roles and code == 0, f"{receipt['role']} exited unexpectedly: {code}")
        if receipt["role"] == "orchestrator":
            if "native_shutdown" not in receipt:
                log = (output / "orchestrator.log").read_bytes()
                receipt["native_shutdown"] = orchestrator_terminal(log.decode(errors="replace"))
                receipt["native_shutdown"]["log_sha256"] = hashlib.sha256(log).hexdigest()
                receipt["owned_at_parent_exit"] = {str(pid): owner.known[pid] for pid in active}
            if active:
                stop(process, receipt, owner)
                require(not owner.refresh(), "Owned orchestrator descendants remain after supervised shutdown")
            complete.add(receipt["role"])
            continue
        if active:
            require(time.time() - receipt["exited_unix"] < 30, f"{receipt['role']} exited with lingering owned workers")
        else:
            complete.add(receipt["role"])
    return complete


def reload_events(log):
    events = []
    for number, line in enumerate(log.splitlines(), 1):
        match = re.search(r"Updated weights to step (\d+) in ", line)
        if match:
            events.append({"version": int(match[1]), "log_line": number, "native_log": line})
    return events


def validate_dcp_checkpoint(directory):
    """Verify the files described by this freshly written native DCP checkpoint."""
    from torch.distributed.checkpoint import FileSystemReader

    directory = Path(directory).resolve()
    metadata_file = directory / ".metadata"
    require(
        metadata_file.is_file() and metadata_file.stat().st_size > 0,
        "Missing or empty final optimizer checkpoint metadata",
    )
    metadata = FileSystemReader(directory).read_metadata()
    require(metadata.storage_data, "Final optimizer metadata has no storage entries")
    storage = {}
    for item in metadata.storage_data.values():
        relative = Path(item.relative_path)
        require(not relative.is_absolute() and ".." not in relative.parts, "DCP storage path escapes its checkpoint")
        path = directory / relative
        require(path.resolve().is_relative_to(directory), "DCP storage resolves outside its checkpoint")
        require(
            type(item.offset) is int and type(item.length) is int and item.offset >= 0 and item.length > 0,
            "Invalid DCP storage range",
        )
        require(
            path.is_file() and path.stat().st_size >= item.offset + item.length,
            "Missing or truncated DCP storage payload: " + str(relative),
        )
        row = storage.setdefault(
            str(relative), {"bytes": path.stat().st_size, "referenced_ranges": 0, "maximum_referenced_end": 0}
        )
        row["referenced_ranges"] += 1
        row["maximum_referenced_end"] = max(row["maximum_referenced_end"], item.offset + item.length)
    return {
        "metadata_entries": len(metadata.storage_data),
        "storage": storage,
        "scope": "Metadata-referenced payload ranges after clean native trainer exit and terminal log; original single-run DCP writer does not emit STABLE",
    }


def verify_derived_configs(baseline, configs):
    for role, row in configs.items():
        require(baseline.file_pin(row["path"]) == row["derived_pin"], "Derived config changed: " + role)


def optimizer_steps(log):
    plain = re.sub(r"\x1b\[[0-9;]*m", "", log)
    return sorted({int(value) for value in re.findall(r"(?<!Micro )\bStep (\d+) \|[^\n]*\| Loss ", plain)})


def tree_pin(path):
    path = Path(path).resolve()
    require(path.is_dir(), "Expected existing local input directory: " + str(path))
    return {str(p.relative_to(path)): file_pin(p) for p in sorted(path.rglob("*")) if p.is_file()}


def stop(process, receipt, owner):
    receipt["owned_processes_stopped"] = False
    try:
        owner.terminate(timeout=20)
        require(process is not None, "Missing Popen handle; cleanup cannot be proven")
        process.wait(timeout=5)
        require(not owner.refresh(), "Owned descendants remain after shutdown")
        receipt["owned_processes_stopped"] = True
    except BaseException as error:
        receipt["cleanup_error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        receipt.update(
            returncode=None if process is None else process.returncode,
            ended_unix=time.time(),
            owned_processes={str(pid): ticks for pid, ticks in owner.known.items()},
            cleanup_events=owner.cleanup_events,
        )


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def launch_args(*arguments):
    return ["uv", "run", "--no-project", "--offline", "--python", sys.executable, sys.executable, "-B", *arguments]


def completed_exit_receipts(report):
    """Accept native workers exiting zero and exactly attributed policy SIGTERM.

    Policy servers are supervised services, so their wrapper may report either
    -SIGTERM or the shell convention 128+SIGTERM after the supervisor stops them.
    A matching cleanup event is required for that role's parent PID and retained
    start identity; a child event or an attempted/failed signal is insufficient.
    This does not permit a failed native trainer/orchestrator to become a pass.
    """
    rows = report["processes"]
    require(
        len(rows) == 4 and {row["role"] for row in rows} == {"policy-0", "policy-1", "trainer", "orchestrator"},
        "Invalid completed role receipt",
    )
    receipts = {}
    for row in rows:
        code = row["returncode"]
        role = row["role"]
        require(type(code) is int, f"{role}: return code must be an integer")
        if code == 0:
            receipts[role] = {"returncode": 0, "accepted_as": "zero_exit"}
            continue
        require(role in ("policy-0", "policy-1"), f"{role}: native completion requires exit zero")
        require(code in (-15, 143), f"{role}: unexpected nonzero policy exit {code}")
        pid = row["pid"]
        owned = row["owned_processes"]
        require(type(pid) is int and pid > 0, f"{role}: invalid parent PID")
        ticks = owned.get(str(pid))
        require(type(ticks) is int and ticks > 0, f"{role}: parent identity is not owned")
        sent = [
            event
            for event in row.get("cleanup_events", [])
            if event.get("operation") == "pidfd_send_signal"
            and event.get("outcome") == "sent"
            and (type(event.get("signal")) is int)
            and (event["signal"] == 15)
            and (type(event.get("pid")) is int)
            and (event["pid"] == pid)
            and (type(event.get("starttime_ticks")) is int)
            and (event["starttime_ticks"] == ticks)
        ]
        require(len(sent) == 1, f"{role}: policy SIGTERM lacks one exact owned-parent cleanup receipt")
        require(row["owned_processes_stopped"] is True, f"{role}: policy cleanup incomplete")
        receipts[role] = {"returncode": code, "accepted_as": "supervised_policy_sigterm", "cleanup_event": sent[0]}
    return receipts
