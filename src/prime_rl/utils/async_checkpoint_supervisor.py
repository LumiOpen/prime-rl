"""Shared native ownership for bounded stock-async fresh and resumed runs."""

import json
import os
import signal
import socket
import time
import traceback
import urllib.error
import urllib.request

from prime_rl.utils import async_checkpoint_lifecycle as lifecycle
from prime_rl.utils.async_checkpoint_owned import OwnedProcesses
from prime_rl.utils.checkpoint_observation import need, pin


def verify_ports(ports):
    need(len(set(ports)) == len(ports), "Role ports collide")
    for port in ports:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError as error:
                raise ValueError(
                    f"Port {port} is unavailable on {socket.gethostname()}; choose distinct ports for parallel attempts"
                ) from error


def supervise(
    *,
    request,
    configs,
    environments,
    native_root,
    output,
    schema,
    prepared_plan,
    runtime_packages,
    completion,
    validate_inputs,
    final_inputs,
    world_size=4,
    execution_receipt=None,
):
    ports = [configs[role]["config"].server.port for role in ("policy-0", "policy-1")]
    ports += [configs[role]["config"].data_parallel_rpc_port for role in ("policy-0", "policy-1")]
    ports += [configs["trainer"]["config"].weight_broadcast.port]
    verify_ports(ports)
    output.mkdir()
    receipts, entries = [], []
    report = {
        "schema": schema,
        "status": "running",
        "qualification": False,
        "simulation": request.get("simulation", False),
        "cleanup_completed": False,
        "source_label": request["source_label"],
        "source_revision": request["source_revision"],
        "observer_revision": request["observer_revision"],
        "launch_id": request["launch_id"],
        "processes": receipts,
        "prepared_plan": prepared_plan,
        "runtime_packages": runtime_packages,
        "execution_receipt": execution_receipt,
        "execution_context": {
            "observed_hostname": socket.gethostname(),
            "scheduler_environment": {
                key: os.environ.get(key) for key in ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_JOB_NODELIST")
            },
        },
    }
    lifecycle.write(output / "result.json", report)
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    previous = {sig: signal.getsignal(sig) for sig in signals}

    def interrupted(sig, frame):
        raise lifecycle.Interrupted(f"Async operator signal/deadline: {sig}")

    for sig in signals:
        signal.signal(sig, interrupted)
    signal.setitimer(signal.ITIMER_REAL, request["timeout_seconds"])
    try:
        for role in ("policy-0", "policy-1"):
            entry = lifecycle.start_owned(
                role,
                lifecycle.launch_args("-m", "prime_rl.entrypoints.inference", "@", str(configs[role]["path"])),
                environments[role],
                native_root,
                output,
                receipts,
                entries,
                OwnedProcesses,
            )
            entry[1]["simulation"] = report["simulation"]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        ready, deadline = set(), time.monotonic() + 900
        while len(ready) != 2:
            lifecycle.check_entries(entries, set(), output, lifecycle.stop)
            need(time.monotonic() < deadline, "Policy startup exceeded 900 seconds")
            for process, receipt, owner in entries:
                role = receipt["role"]
                port = configs[role]["config"].server.port
                if role in ready or not lifecycle.owns_listener(owner, port):
                    continue
                try:
                    with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                        health_status = response.status
                    with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
                        models = json.load(response)
                except (urllib.error.URLError, TimeoutError):
                    continue
                need(
                    request["parent_model"] in {row["id"] for row in models["data"]},
                    "Owned policy advertises wrong parent",
                )
                receipt["ready_unix"] = time.time()
                receipt["readiness"] = {
                    "observed_hostname": socket.gethostname(),
                    "port": port,
                    "owned_listener": True,
                    "health_status": health_status,
                }
                ready.add(role)
            time.sleep(0.2)
        for role in ("trainer", "orchestrator"):
            arguments = (
                (
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc_per_node",
                    str(world_size),
                    "--module",
                    "prime_rl.entrypoints.trainer",
                )
                if role == "trainer"
                else ("-m", "prime_rl.entrypoints.orchestrator")
            )
            entry = lifecycle.start_owned(
                role,
                lifecycle.launch_args(*arguments, "@", str(configs[role]["path"])),
                environments[role],
                native_root,
                output,
                receipts,
                entries,
                OwnedProcesses,
            )
            entry[1]["simulation"] = report["simulation"]
        while lifecycle.check_entries(entries, {"trainer", "orchestrator"}, output, lifecycle.stop) != {
            "trainer",
            "orchestrator",
        }:
            lifecycle.verify_derived_configs(lifecycle, configs)
            lifecycle.write(output / "result.json", report)
            time.sleep(1)
        # Capture the retained ownership identities before checking native worker receipts.
        for _, receipt, owner in entries:
            owner.refresh()
            receipt["owned_processes"] = {str(pid): ticks for pid, ticks in owner.known.items()}
        report["completion"] = completion(configs, output, receipts)
        lifecycle.verify_derived_configs(lifecycle, configs)
        validate_inputs()
        report["status"] = "completed"
    except BaseException:
        report["status"] = "failed"
        report["failure"] = traceback.format_exc()
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for sig in signals:
            signal.signal(sig, signal.SIG_IGN)
        errors = []
        for process, receipt, owner in reversed(entries):
            try:
                lifecycle.stop(process, receipt, owner)
            except BaseException as error:
                errors.append(f"{receipt['role']}: {type(error).__name__}: {error}")
        try:
            report.update(final_inputs())
        except BaseException as error:
            errors.append(f"Immutable input verification: {type(error).__name__}: {error}")
        report["cleanup_completed"] = not errors and all(row["owned_processes_stopped"] for row in receipts)
        if report["status"] == "completed":
            try:
                report["accepted_exit_receipts"] = lifecycle.completed_exit_receipts(report)
            except BaseException as error:
                errors.append(f"Terminal role exit verification: {type(error).__name__}: {error}")
        try:
            report["logs"] = {row["role"]: pin(output / f"{row['role']}.log") for row in receipts}
        except BaseException as error:
            errors.append(f"Final role log verification: {type(error).__name__}: {error}")
        if errors or not report["cleanup_completed"]:
            report["status"] = "failed"
            report["cleanup_errors"] = errors
        report["ended_unix"] = time.time()
        lifecycle.write(output / "result.json", report)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if errors:
            raise RuntimeError("Async cleanup or immutable input verification failed; inspect result.json")
    return report
