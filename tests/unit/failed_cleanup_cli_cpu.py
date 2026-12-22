"""Explicit CPU/site adapters around the actual native CLI and its exit status."""

import json
import os
import socket
import sys
import time
from pathlib import Path

from prime_rl.utils import run_prepared
from prime_rl.utils import run_prepared_components as components
from tests.unit.checkpoint_recovery_services_cpu import cpu_commands


def main():
    directory, task, case = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    hostname = "cpu-judge" if task == 2 else f"127.0.0.{task + 1}"
    os.environ.update(
        SLURM_PROCID=str(task),
        SLURM_NODEID=str(task),
        SLURM_LOCALID="0",
        SLURM_NTASKS="3",
        SLURM_STEP_NUM_NODES="3",
        SLURM_JOB_ID="123",
        SLURM_STEP_ID="4",
        SLURMD_NODENAME=hostname,
        PRIME_RL_TRAINER_RDZV_PORT="29531",
        OMP_NUM_THREADS="1",
        PRIME_CPU_CLEANUP_CASE=case,
    )
    socket.gethostname = lambda: hostname
    resolve = socket.getaddrinfo
    socket.getaddrinfo = lambda host, *args, **kwargs: resolve(
        {"cpu-trainer": "127.0.0.1", "cpu-judge": "127.0.0.3"}.get(host, host), *args, **kwargs
    )
    components.observe_devices = lambda environment, plan: (False, list(range(4)))
    components.commands = cpu_commands
    write = components.write_report
    stop = components.LocalProcesses.stop
    injected = set()

    def record(event):
        with (directory / f"cli-events-{task}.jsonl").open("a") as stream:
            stream.write(json.dumps({"event": event, "time": time.monotonic()}) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def write_with_fault(path, value):
        if case == "failure_write" and task == 0 and path.name == "failure.json":
            record("injected_failure_write")
            raise OSError("injected failure-file publication error")
        if case == "lifecycle_write" and task == 2 and path.name == "lifecycle.json":
            record("injected_lifecycle_write")
            raise OSError("injected lifecycle publication error")
        if path.name == "run-completion.json" and value.get("failure") is not None:
            record("final_write_started")
            time.sleep(2)
        write(path, value)
        if path.name == "run-completion.json" and value.get("failure") is not None:
            record("final_write_finished")

    def stop_with_fault(self, name, **kwargs):
        record("stop_" + name)
        if case == "stop" and task == 1 and name == "inference-0" and name not in injected:
            injected.add(name)
            raise OSError("injected local-stop error")
        return stop(self, name, **kwargs)

    components.write_report = write_with_fault
    components.LocalProcesses.stop = stop_with_fault
    if case in {"lifecycle_write", "dead_peer", "dead_coordinator"}:
        components.failed_cleanup_budgets = lambda *args: (3, 7)
    record("main_entered")
    sys.argv = ["prime_rl.utils.run_prepared", str(directory), "--timeout-seconds", "25"]
    run_prepared.main()


if __name__ == "__main__":
    main()
