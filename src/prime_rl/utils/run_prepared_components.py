"""Fixed trainer-node plus policy/coordinator workers inside one existing Slurm step."""

from __future__ import annotations

import inspect
import json
import os
import re
import signal
import socket
import subprocess
import time
import tomllib
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from prime_rl.utils.component_plan import KINDS, decode_plan, producer_context
from prime_rl.utils.component_services import (
    coordinator_task,
    deployment_class,
    is_service,
    kinds,
    policy_services,
    reserved_ports,
    selected_devices,
    service_component,
    service_tasks,
    single_node,
    trainer_tasks,
)
from prime_rl.utils.device_visibility import child_gpu_environment, physical_gpu_ids
from prime_rl.utils.diagnostic_supervision import OwnedProcesses
from prime_rl.utils.prepare_components import _bytes, _unique_object
from prime_rl.utils.rl_observation import checkpoint_manifest, digest, read_journals, verify
from prime_rl.utils.run_prepared import (
    CONTROL_ENV,
    CompletionInspector,
    collect_completion,
    inventory,
    need,
    pin,
    runtime_identity,
    source_inventory,
    write_report,
)


def read_record(path):
    need(path == path.resolve(), f"Control record must not traverse a symlink: {path}")
    return json.loads(path.read_text(), object_pairs_hook=_unique_object)


FAILED_CLEANUP_WAIT_SECONDS = 180
FAILED_CLEANUP_MARGIN_SECONDS = 60
LOCAL_CLEANUP_COMPONENT_SECONDS = 27


def failed_launch(directory, report):
    """Recover shared membership even when a worker failed before local readiness."""
    control = directory / "component-execution"
    path = control / "launch.json"
    if not path.exists():
        return None
    launch_pin = pin(path)
    launch = read_record(path)
    bootstrap = read_record(control / "bootstrap.json")
    binding = input_binding(report)
    need(
        launch["binding"] == bootstrap["binding"] == binding
        and launch["observation_id"] == bootstrap["observation_id"] == report["observation_id"]
        and launch["step"] == bootstrap["step"]
        and bootstrap["source"] == report["source"]
        and bootstrap["parent"] == report["parent"]
        and pin(control / "bootstrap.json") == report["bootstrap"],
        "Failed cleanup has a foreign launch or bootstrap",
    )
    need(
        [row["task"] for row in launch["tasks"]] == list(range(report["plan"]["nodes"])),
        "Failed cleanup launch roster differs",
    )
    preflights = {
        index: read_record(control / "tasks" / str(index) / "preflight.json")
        for index in range(report["plan"]["nodes"])
    }
    validate_preflights(preflights, bootstrap, report["plan"])
    endpoint = f"{preflights[0]['scheduler']['node_name']}:{preflights[0]['scheduler']['rdzv_port']}"
    need(launch["rdzv_endpoint"] == endpoint, "Failed cleanup rendezvous differs")
    for row in launch["tasks"]:
        preflight_path = control / "tasks" / str(row["task"]) / "preflight.json"
        preflight = preflights[row["task"]]
        need(
            row["preflight"] == pin(preflight_path)
            and preflight["binding"] == binding
            and preflight["observation_id"] == report["observation_id"]
            and preflight["scheduler"]["task"] == row["task"]
            and step_binding(preflight["scheduler"]) == launch["step"]
            and row["hostname"] == preflight["scheduler"]["hostname"]
            and row["role"] == preflight["role"]
            and row["trainer_ranks"] == report["plan"]["tasks"][row["task"]]["trainer_ranks"]
            and row["commands"]
            == commands(
                directory,
                report["plan"],
                row["task"],
                preflight["runtime"]["python_executable"],
                launch["rdzv_endpoint"],
                report["observation_id"],
            ),
            "Failed cleanup preflight or command differs",
        )
    need(pin(path) == launch_pin, "Failed cleanup launch changed while reading")
    need(report["launch"] is None or report["launch"] == launch_pin, "Failed cleanup launch changed")
    report["launch"] = launch_pin
    return launch


def failed_cleanup_budgets(launch, coordinator):
    local = {row["task"]: LOCAL_CLEANUP_COMPONENT_SECONDS * len(row["commands"]) for row in launch["tasks"]}
    wait = max(FAILED_CLEANUP_WAIT_SECONDS, max(local.values()) + FAILED_CLEANUP_MARGIN_SECONDS)
    return wait, wait + local[coordinator] + FAILED_CLEANUP_MARGIN_SECONDS


def failed_lifecycle(directory, report, placement):
    path = directory / "component-execution/tasks" / str(placement["task"]) / "lifecycle.json"
    before = pin(path)
    value = read_record(path)
    need(
        value["task"] == placement["task"]
        and value["observation_id"] == report["observation_id"]
        and value["binding"] == input_binding(report)
        and value["preflight"] == placement["preflight"]
        and value["status"] in {"failed", "stopped"}
        and isinstance(value["components"], dict)
        and set(value["components"]) <= set(placement["commands"]),
        "Failed cleanup lifecycle identity differs",
    )
    for name, component in value["components"].items():
        need(
            component["command"] == placement["commands"][name]
            and type(component["owned_processes_stopped"]) is bool
            and (component["cleanup_error"] is None or isinstance(component["cleanup_error"], str)),
            "Failed cleanup component record is invalid",
        )
    need(pin(path) == before, "Failed cleanup lifecycle changed while reading")
    return {"task": placement["task"], "preflight": placement["preflight"], "lifecycle": before}, value


def finish_failed_components(directory, report, task, launch):
    """Delay nonzero CLI exit until all cleanup attempts precede the final report."""
    coordinator = coordinator_task(report["plan"])
    coordinator_wait, peer_wait = failed_cleanup_budgets(launch, coordinator)
    deadline = time.monotonic() + (coordinator_wait if task == coordinator else peer_wait)
    output = directory / "run-completion.json"
    issues = {}
    receipts = {}
    lifecycles = {}
    while True:
        if task == coordinator:
            for placement in launch["tasks"]:
                index = placement["task"]
                try:
                    receipts[index], lifecycles[index] = failed_lifecycle(directory, report, placement)
                    issues.pop(index, None)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    receipts.pop(index, None)
                    lifecycles.pop(index, None)
                    issues[index] = f"{type(error).__name__}: {error}"
            if len(receipts) == len(launch["tasks"]) or time.monotonic() >= deadline:
                if issues:
                    report["failure"] += f"; Failed cleanup barrier incomplete: {issues}"
                unclean = []
                for index in sorted(receipts):
                    value = lifecycles[index]
                    if set(value["components"]) != set(launch["tasks"][index]["commands"]) or any(
                        not component["owned_processes_stopped"] or component["cleanup_error"] is not None
                        for component in value["components"].values()
                    ):
                        unclean.append(index)
                if unclean:
                    report["failure"] += f"; Failed cleanup incomplete or unclean component attempts: {unclean}"
                report["task_receipts"] = [receipts[index] for index in sorted(receipts)]
                report["status"] = "failed"
                write_report(output, report)
                return report
        else:
            try:
                result = read_record(output)
                need(
                    result["status"] == "failed"
                    and isinstance(result["failure"], str)
                    and bool(result["failure"])
                    and isinstance(result["task_receipts"], list)
                    and result["observation_id"] == report["observation_id"]
                    and input_binding(result) == input_binding(report)
                    and result["source"] == report["source"]
                    and result["launch"] == report["launch"]
                    and result["bootstrap"] == report["bootstrap"],
                    "Failed cleanup awaits the bound terminal coordinator report",
                )
                listed = result["task_receipts"]
                indices = [row["task"] for row in listed]
                need(
                    all(type(index) is int and 0 <= index < len(launch["tasks"]) for index in indices)
                    and indices == sorted(set(indices)),
                    "Failed cleanup final task receipt roster is invalid",
                )
                for receipt in listed:
                    need(
                        receipt == failed_lifecycle(directory, report, launch["tasks"][receipt["task"]])[0],
                        "Failed cleanup final lifecycle pin differs",
                    )
                return result
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                issues[coordinator] = f"{type(error).__name__}: {error}"
            if time.monotonic() >= deadline:
                report["failure"] += f"; Failed cleanup coordinator release timed out: {issues}"
                report["status"] = "failed"
                path = directory / "component-execution/tasks" / str(task) / "failure.json"
                write_report(
                    path,
                    {
                        "task": task,
                        "observation_id": report["observation_id"],
                        "binding": input_binding(report),
                        "failure": report["failure"],
                    },
                )
                return report
        # Ordinary tick() intentionally aborts on peer failures and signals.
        time.sleep(0.1)


def scheduler_identity(environment, plan, hostname):
    """Observe one worker per node, with explicit assignment and rendezvous controls."""

    def integer(name, default=None):
        value = environment.get(name, default)
        need(isinstance(value, str) and value.isascii() and value.isdecimal(), f"Invalid or missing {name}")
        return int(value)

    task = integer("SLURM_PROCID")
    need(task < plan["nodes"] and task == integer("SLURM_NODEID"), "Task and node index must match the plan")
    need(integer("SLURM_LOCALID") == 0, "Require one native worker per node")
    need(integer("SLURM_NTASKS") == integer("SLURM_STEP_NUM_NODES") == plan["nodes"], "Wrong Slurm step size")
    node_name = environment.get("SLURMD_NODENAME")
    need(
        isinstance(node_name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", node_name),
        "Missing or invalid scheduler hostname",
    )
    need(hostname.split(".")[0] == node_name.split(".")[0], "Worker hostname differs from its scheduler node")
    port = integer("PRIME_RL_TRAINER_RDZV_PORT")
    need(1024 <= port <= 65535, "Trainer rendezvous port must be in 1024..65535")
    return {
        "task": task,
        "node": task,
        "local_task": 0,
        "nodes": plan["nodes"],
        "job_id": integer("SLURM_JOB_ID"),
        "step_id": integer("SLURM_STEP_ID"),
        "restart_count": integer("SLURM_RESTART_COUNT", "0"),
        "hostname": hostname,
        "node_name": node_name,
        "rdzv_port": port,
    }


def step_binding(scheduler):
    return {key: scheduler[key] for key in ("nodes", "job_id", "step_id", "restart_count", "rdzv_port")}


def prepare_component_run(directory):
    """Read local assets/source explicitly; the config-package decoder stays pure."""
    from prime_rl.orchestrator.train_source import validate_exclude_tasks
    from prime_rl.utils.pathing import get_ckpt_dir, get_step_path, get_weights_dir

    directory = Path(directory).resolve()
    handoff = read_record(directory / "handoff.json")
    # Confine the adapter's reads before invoking the decoder's exact-file-set check.
    classes = kinds(handoff["files"], KINDS)
    names = {"bindings.json", "parent.json", "judge-parent.json", "recovery.json"} | {
        name + suffix for name in classes for suffix in (".template.toml", ".toml", ".effective.toml")
    }
    names.update(name for name in handoff["files"] if re.fullmatch(r"inference-[0-9]+(?:\.effective)?\.toml", name))
    need(set(handoff["files"]) <= names, "Unexpected prepared component file")
    files = {name: (directory / name).read_bytes() for name in handoff["files"]}
    classes["deployment"] = deployment_class(tomllib.loads(files["deployment.toml"].decode()))
    plan = decode_plan(handoff, files, directory, expected_producer=producer_context(), require_parent=True)
    forbidden = sorted(
        key
        for key in os.environ
        if key
        in CONTROL_ENV
        | {
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "LOCAL_WORLD_SIZE",
            "GROUP_RANK",
            "NODE_RANK",
            "MASTER_ADDR",
            "MASTER_PORT",
        }
        or key.startswith(
            (
                "PRIME_RL_PARITY_",
                "PRIME_RL_EXACT_",
                "PRIME_RL_OBSERVATION_",
                "PRIME_RL_PREPARED_",
                "PRIME_RL_NATIVE_BF16_",
                "TORCHELASTIC_",
            )
        )
    )
    need(not forbidden, f"Prepared workers own process/observation controls; remove {forbidden}")
    configs = {name: cls.model_validate(tomllib.loads(files[name + ".toml"].decode())) for name, cls in classes.items()}
    if configs["orchestrator"].exclude_tasks_path is not None:
        validate_exclude_tasks(configs["orchestrator"].exclude_tasks_path)
    parent = inventory(plan["parent_directory"])
    need(parent == json.loads(files["parent.json"]), "Parent changed after preparation")
    checkpoint_manifest(plan["parent_directory"])
    judge_parent = None
    if "judge" in plan:
        judge_parent = inventory(plan["judge"]["model"])
        need(judge_parent == json.loads(files["judge-parent.json"]), "Judge model changed after preparation")
        checkpoint_manifest(plan["judge"]["model"])
    source = source_inventory()
    need(
        all(Path(inspect.getfile(cls)).resolve().is_relative_to(source["checkout"]) for cls in classes.values()),
        "Native configuration modules must come from selected source",
    )
    runtime = runtime_identity(Path(source["checkout"]))
    steps, run_dir = plan["max_steps"], directory / "run"
    report = {
        "schema_version": 2,
        "kind": "prime_rl_run_completion",
        "status": "incomplete",
        "qualification": "unassessed",
        "qualified": False,
        "release_eligible": False,
        "descendant_reuse": False,
        "optimizer_completion_verified": False,
        "export_and_evaluation_verified": False,
        "prepared": {
            "directory": str(directory),
            "handoff": pin(directory / "handoff.json"),
            "files": handoff["files"],
            "run_dir": str(run_dir),
            "components": {
                name: {
                    "submitted_config": pin(directory / (name + ".toml")),
                    "effective_config": pin(directory / (name + ".effective.toml")),
                }
                for name in [*classes, *(p["name"] for p in plan.get("policies", []))]
            },
        },
        "source": source,
        "runtime": runtime,
        "parent": parent,
        "judge_parent": judge_parent,
        "plan": plan,
        "configured": {
            "max_steps": steps,
            "policy_replicas": len(policy_services(plan)),
            "trainer_ranks": list(range(plan["trainer_world_size"])),
            "checkpoint_path": str(get_step_path(get_ckpt_dir(run_dir), steps) / "trainer"),
            "export_path": str(get_step_path(get_weights_dir(run_dir), steps)),
            "parent_directory": plan["parent_directory"],
            "native_bf16": (
                configs["trainer"].native_bf16.model_dump() if configs["trainer"].native_bf16 is not None else None
            ),
        },
        "readback_config": None,
        "readback_scope": "not_required_by_current_postrun_contract",
        "observation_id": None,
        "observation_directory": str(directory / "observations"),
        "updates": None,
        "artifacts": None,
        "final_saves": None,
        "observation": None,
        "observation_journals": None,
        "lifecycle": None,
        "failure": None,
        "bootstrap": None,
        "launch": None,
        "task_receipts": None,
    }
    if "recovery" in plan:
        from prime_rl.utils.checkpoint_recovery import verify_document

        recovery = verify_document(json.loads(files["recovery.json"]))
        if recovery["restore"] is not None:
            previous = recovery["restore"]["source"]
            need(
                previous["native_source_sha256"] == source["content_sha256"] and previous["runtime"] == runtime,
                "Recovery native source or runtime changed",
            )
        report["configured"]["recovery"] = recovery
    return report, configs


def input_binding(report):
    return {
        "prepared_handoff_sha256": report["prepared"]["handoff"]["sha256"],
        "source_content_sha256": report["source"]["content_sha256"],
        "parent_content_sha256": report["parent"]["content_sha256"],
        "plan_sha256": digest(report["plan"]),
        "judge_parent_sha256": digest(report.get("judge_parent")),
    }


def commands(directory, plan, task, python, endpoint, observation_id):
    result = {}
    if task in trainer_tasks(plan):
        result["trainer"] = [
            python,
            "-m",
            "torch.distributed.run",
            f"--nnodes={plan['trainer_nodes']}",
            f"--nproc-per-node={len(plan['tasks'][task]['trainer_ranks'])}",
            f"--node-rank={trainer_tasks(plan).index(task)}",
            "--rdzv-backend=static",
            f"--rdzv-endpoint={endpoint}",
            f"--rdzv-id={observation_id}",
            "--max-restarts=0",
            "-m",
            "prime_rl.trainer.rl.train",
            "@",
            str(directory / "trainer.toml"),
        ]
    for policy in policy_services(plan):
        if policy["task"] == task:
            result[policy["name"]] = [
                python,
                "-m",
                "prime_rl.entrypoints.inference",
                "@",
                str(directory / (policy["name"] + ".toml")),
            ]
    if task == coordinator_task(plan):
        result["orchestrator"] = [
            python,
            "-m",
            "prime_rl.entrypoints.orchestrator",
            "@",
            str(directory / "orchestrator.toml"),
        ]
    if plan.get("judge", {}).get("task") == task:
        result["judge"] = [python, "-m", "prime_rl.entrypoints.inference", "@", str(directory / "judge.toml")]
    return result


def validate_preflights(records, bootstrap, plan):
    need(set(records) == set(range(plan["nodes"])), "Incomplete or unexpected worker set")
    hosts = set()
    for task, record in records.items():
        need(
            record["binding"] == bootstrap["binding"] and record["observation_id"] == bootstrap["observation_id"],
            "Worker joined stale or mismatched inputs",
        )
        scheduler = record["scheduler"]
        need(step_binding(scheduler) == bootstrap["step"] and scheduler["task"] == task, "Worker step/task differs")
        need(scheduler["hostname"] not in hosts, "Workers must occupy distinct hosts")
        hosts.add(scheduler["hostname"])
        need(record["role"] == plan["tasks"][task]["role"], "Worker role differs from plan")
        assigned = record["assigned_devices"]
        need(len(assigned) == plan["gpus_per_node"] and len(set(assigned)) == len(assigned), "Wrong assigned GPU count")
        expected = selected_devices(plan, task, assigned)
        need(record["selected_devices"] == expected, "Wrong local component GPU selection")
        need(
            record["source"] == bootstrap["source"] and record["parent"] == bootstrap["parent"],
            "Worker source/parent differs",
        )


class LocalProcesses:
    """Own only this node's component trees; failed cleanup never becomes success."""

    def __init__(self, directory):
        self.directory = directory
        self.children = {}

    def start(self, name, command, environment):
        marker = str(uuid.uuid4())
        owner = OwnedProcesses(None, marker)
        entry = {
            "command": command,
            "owner": owner,
            "process": None,
            "intentional_shutdown": False,
            "cleanup_error": None,
            "launch_started": True,
        }
        self.children[name] = entry
        with (self.directory / (name + ".log")).open("xb") as log:
            process = subprocess.Popen(
                command,
                env={**environment, "PRIME_RL_SUPERVISOR_ID": marker},
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        entry["process"] = process
        owner.root_pid = process.pid
        owner.refresh()

    def check(self):
        for name, entry in self.children.items():
            active = entry["owner"].refresh()
            process = entry["process"]
            code = process.poll()
            if entry["intentional_shutdown"]:
                need(
                    code is not None and not active and entry["cleanup_error"] is None,
                    f"{name} did not stop after requested shutdown",
                )
                continue
            need(code is None or (not is_service(name) and code == 0), f"{name} exited unexpectedly: {code}")

    def finished(self, name):
        entry = self.children[name]
        process = entry["process"]
        if process.poll() is None:
            return False
        need(process.returncode == 0, f"{name} failed: {process.returncode}")
        return not entry["owner"].refresh()

    def stop(self, name, *, intentional=False):
        entry = self.children[name]
        process = entry["process"]
        if intentional:
            need(process is not None and process.poll() is None, "Policy died before requested shutdown")
        entry["intentional_shutdown"] = intentional
        try:
            entry["owner"].terminate(timeout=20)
            need(process is not None, "Launch handle missing; pre-exec process ownership remains unknown")
            process.wait(timeout=2)
            need(not entry["owner"].refresh(), f"{name} descendants survived cleanup")
        except Exception as error:
            entry["cleanup_error"] = f"{type(error).__name__}: {error}"

    def receipt(self):
        return {
            name: {
                "command": entry["command"],
                "pid": None if entry["process"] is None else entry["process"].pid,
                "exit_code": None if entry["process"] is None else entry["process"].poll(),
                "intentional_shutdown": entry["intentional_shutdown"],
                "owned_processes": {str(pid): ticks for pid, ticks in sorted(entry["owner"].known.items())},
                "owned_processes_stopped": entry["process"] is not None and not entry["owner"].refresh(),
                "cleanup_error": entry["cleanup_error"],
                "cleanup_events": entry["owner"].cleanup_events,
            }
            for name, entry in self.children.items()
        }


def policy_ready(endpoint, report, owner):
    url = endpoint.removesuffix("/v1") + "/consistent/status"
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=1) as response:
            status = json.load(response)
    except (OSError, urllib.error.URLError):
        return False
    need(status.get("mode") == "request_drain", "Policy does not expose request_drain status")
    need(
        status.get("transport", "filesystem") == ("nccl" if "nccl" in report["plan"] else "filesystem"),
        "Policy transport differs from the prepared plan",
    )
    need(
        not status.get("error") and not status.get("poison_receipt") and not status.get("poison_record_error"),
        "Policy consistency is poisoned",
    )
    need(status.get("state") == "open", "Policy admission was not open at startup")
    need(isinstance(status.get("engine_id"), str) and bool(status["engine_id"]), "Policy has no engine identity")
    if not Path(report["observation_directory"]).exists():
        return False
    initial = [
        row
        for row in read_journals(
            report["observation_directory"],
            process_owners={(socket.gethostname(), pid) for pid in owner.refresh()},
            allow_incomplete=True,
        )
        if row["event"] == "request_consistency_initialized" and row["payload"].get("engine_id") == status["engine_id"]
    ]
    if not initial:
        return False
    need(
        len(initial) == 1
        and initial[0]["observation_id"] == report["observation_id"]
        and initial[0]["payload"]["engine_id"] == status["engine_id"]
        and initial[0]["host"] == socket.gethostname()
        and initial[0]["pid"] in owner.refresh(),
        "Policy endpoint is not the owned observed frontend",
    )
    return {"engine_id": status["engine_id"], "frontend": {"host": initial[0]["host"], "pid": initial[0]["pid"]}}


def validate_service_host(endpoint, scheduler, *, local=False):
    from urllib.parse import urlsplit

    from prime_rl.utils.component_plan import _loopback

    host = urlsplit(endpoint).hostname
    if local and _loopback(host):
        return
    addresses = lambda name: {item[4][0] for item in socket.getaddrinfo(name, None, type=socket.SOCK_STREAM)}
    need(
        bool(addresses(host) & addresses(scheduler["node_name"])),
        "Service endpoint does not address its observed assigned host",
    )


def owns_listener(owner, port):
    """Require a listening socket owned by this local process tree on Linux."""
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


def judge_ready(judge, owner):
    from urllib.parse import urlsplit

    if not owns_listener(owner, urlsplit(judge["endpoint"]).port):
        return False
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(judge["endpoint"] + "/v1/models", timeout=1) as response:
            models = json.load(response)
    except (OSError, urllib.error.URLError):
        return False
    need(
        judge["model"] in {model["id"] for model in models["data"]}, "Owned judge does not serve the pinned judge model"
    )
    return True


def observe_devices(environment, plan):
    import torch

    rocm = bool(torch.version.hip)
    assigned = physical_gpu_ids(environment, rocm=rocm)
    need(
        assigned is not None and len(assigned) == plan["gpus_per_node"],
        "Require an explicit exact per-node GPU assignment",
    )
    need(torch.cuda.device_count() == plan["gpus_per_node"], "Runtime visible GPU count differs from assigned count")
    return rocm, assigned


def terminal_service_receipts(report, services, owners, orchestrator_owners):
    """Authorize process shutdown using durable frontend closure and acknowledgement rows."""
    rows = read_journals(report["observation_directory"], process_owners=owners, allow_incomplete=True)
    need(
        all(row["observation_id"] == report["observation_id"] for row in rows),
        "Terminal receipts belong to another run",
    )
    need(
        not any(row["event"] == "request_consistency_poisoned" for row in rows), "Policy terminal lifetime is poisoned"
    )
    result = {}
    for name, service in services.items():
        if name == "judge":
            continue
        engine = service["engine_id"]
        closed = [
            row
            for row in rows
            if row["event"] == "request_consistency_closed" and row["payload"].get("engine_id") == engine
        ]
        ack = [
            row
            for row in rows
            if row["event"] == "request_consistency_close_acknowledged" and row["payload"].get("engine_id") == engine
        ]
        if not closed or not ack:
            return None
        need(len(closed) == len(ack) == 1, "Policy has duplicate terminal receipts")
        closure, acknowledgement = closed[0], ack[0]
        expected = {key: closure["payload"][key] for key in ("engine_id", "close_id", "generation")}
        expected["closure_receipt"] = closure["receipt"]
        need(
            acknowledgement["payload"] == expected
            and (acknowledgement["host"], acknowledgement["pid"]) in orchestrator_owners
            and {"host": closure["host"], "pid": closure["pid"]} == service["frontend"]
            and (acknowledgement["host"], acknowledgement["pid"]) != (closure["host"], closure["pid"]),
            "Policy closure/acknowledgement differs from its owned frontend",
        )
        result[engine] = {"closure": closure["receipt"], "acknowledgement": acknowledgement["receipt"]}
    return result


def bounded_observation(report):
    previous = signal.getsignal(signal.SIGALRM)

    def expired(signum, frame):
        raise TimeoutError("Final observation exceeded its authored drain budget")

    try:
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, report["plan"].get("observation_timeout_seconds", 30))
        return verify(report["observation_directory"], report["observation_id"])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def rank_ownership(preflights, lifecycles, plan, observation_id):
    result = {}
    for task in range(plan["nodes"]):
        preflight, lifecycle = preflights[task], lifecycles[task]
        need(
            lifecycle["task"] == task
            and lifecycle["observation_id"] == observation_id
            and lifecycle["binding"] == preflight["binding"]
            and lifecycle["preflight"] == preflight["_pin"],
            "Lifecycle belongs to a different worker attempt",
        )
        need(
            lifecycle["status"] == "stopped" and lifecycle["failure"] is None, f"Task {task} did not stop successfully"
        )
        components = lifecycle["components"]
        need(set(components) == set(preflight["commands"]), "Lifecycle component set differs")
        for name, component in components.items():
            need(
                component["command"] == preflight["commands"][name]
                and component["owned_processes_stopped"] is True
                and component["cleanup_error"] is None,
                "Component command or cleanup differs",
            )
            need(component["intentional_shutdown"] is is_service(name), "Unexpected requested component shutdown")
            if is_service(name):
                need(component["exit_code"] in (0, -signal.SIGTERM, -signal.SIGKILL), "Policy did not stop on request")
            else:
                need(component["exit_code"] == 0, "Component exit was unsuccessful")
        if task in trainer_tasks(plan):
            for local_rank, rank in enumerate(plan["tasks"][task]["trainer_ranks"]):
                result[rank] = {
                    "host": preflight["scheduler"]["hostname"],
                    "runtime": preflight["runtime"],
                    "owned_processes": components["trainer"]["owned_processes"],
                    "attribution": {
                        "task": task,
                        "local_rank": local_rank,
                        "local_world_size": len(plan["tasks"][task]["trainer_ranks"]),
                        "step": step_binding(preflight["scheduler"]),
                        "observation_id": observation_id,
                    },
                }
    return result


def run_components(directory, timeout_seconds):
    """Every task runs this same owner; only the policy task publishes global completion."""
    report, configs = prepare_component_run(directory)
    plan = report["plan"]
    scheduler = scheduler_identity(os.environ, plan, socket.gethostname())
    task = scheduler["task"]
    coordinator = task == coordinator_task(plan)
    if single_node(plan):
        ports = reserved_ports(plan, configs)
        need(scheduler["rdzv_port"] not in ports.values(), "Trainer rendezvous port overlaps a component port")
    control = directory / "component-execution"
    output = directory / "run-completion.json"
    deadline = time.monotonic() + timeout_seconds
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    interrupted = []
    for sig in previous:
        signal.signal(sig, lambda signum, frame: interrupted.append(signum))
    local = None
    task_dir = None
    bootstrap = None
    preflight = None
    inspector = None
    receipt_written = False
    coordinator_claimed = False
    task_claimed = False

    def tick():
        need(not interrupted, f"Worker received signal {interrupted}")
        need(time.monotonic() < deadline, "Native component lifetime exceeded --timeout-seconds")
        if control.exists():
            failures = list(control.glob("tasks/*/failure.json"))
            need(not failures, f"Peer worker failed: {[str(path) for path in failures]}")
        if "nccl" in plan:
            failure_path = Path(report["observation_directory"]) / "nccl-failed.json"
            if failure_path.exists():
                failure = read_record(failure_path)
                need(failure["observation_id"] == report["observation_id"], "Foreign NCCL group failure")
                raise RuntimeError(f"NCCL transfer group failed; terminate every participant: {failure['reason']}")
        if inspector is not None:
            inspector.scan()
        if local is not None:
            local.check()

    def wait_record(path):
        while True:
            tick()
            if path.exists():
                return read_record(path)
            time.sleep(0.1)

    def bound_record(path):
        value = wait_record(path)
        need(
            value["observation_id"] == report["observation_id"] and value["binding"] == input_binding(report),
            f"Stale or mismatched worker control: {path}",
        )
        return value

    def exact_tasks():
        need(
            {path.name for path in (control / "tasks").iterdir()} == {str(index) for index in range(plan["nodes"])},
            "Unexpected or missing native task directory",
        )

    def publish_lifecycle(failure):
        nonlocal receipt_written
        components = local.receipt() if local is not None else {}
        clean = all(item["owned_processes_stopped"] and item["cleanup_error"] is None for item in components.values())
        value = {
            "task": task,
            "observation_id": report["observation_id"],
            "binding": input_binding(report),
            "preflight": pin(task_dir / "preflight.json") if preflight is not None else None,
            "status": "stopped" if failure is None and clean else "failed",
            "failure": failure,
            "components": components,
        }
        write_report(task_dir / "lifecycle.json", value)
        receipt_written = True
        return value

    try:
        if coordinator:
            for name in (
                "run",
                "observations",
                "run-completion.json",
                "run-lifecycle.json",
                "final-readback.toml",
                "component-execution",
            ):
                need(
                    not (directory / name).exists() and not (directory / name).is_symlink(),
                    f"Prepared run must be fresh: {name}",
                )
            # This mkdir is the exclusive distributed claim. A losing coordinator writes nothing.
            control.mkdir(mode=0o700)
            coordinator_claimed = True
            (control / "tasks").mkdir()
            (control / "coordinator-owner.json").write_text(json.dumps({"scheduler": scheduler, "pid": os.getpid()}))
            report["observation_id"] = str(uuid.uuid4())
            with output.open("x") as stream:
                json.dump(report, stream)
            if configs["trainer"].model.compute_dtype == "float32":
                from prime_rl.utils.config import to_toml_dict
                from prime_rl.utils.sampler_readback import validate_readback_config

                readback = configs["inference"].model_copy(deep=True)
                validate_readback_config(readback)
                with (directory / "final-readback.toml").open("xb") as stream:
                    stream.write(_bytes(to_toml_dict(readback)))
                report["readback_config"] = pin(directory / "final-readback.toml")
                report["readback_scope"] = "native_fp32_final_export_readback"
            bootstrap = {
                "observation_id": report["observation_id"],
                "binding": input_binding(report),
                "step": step_binding(scheduler),
                "source": report["source"],
                "parent": report["parent"],
                "readback_config": report["readback_config"],
                "readback_scope": report["readback_scope"],
            }
            write_report(control / "bootstrap.json", bootstrap)
        else:
            bootstrap = wait_record(control / "bootstrap.json")
            need(
                bootstrap["step"] == step_binding(scheduler) and bootstrap["binding"] == input_binding(report),
                "Bootstrap belongs to different step or inputs",
            )
            report["observation_id"] = bootstrap["observation_id"]
            uuid.UUID(report["observation_id"])
            report["readback_config"] = bootstrap["readback_config"]
            report["readback_scope"] = bootstrap["readback_scope"]
        report["bootstrap"] = pin(control / "bootstrap.json")
        task_dir = control / "tasks" / str(task)
        task_dir.mkdir(mode=0o700)
        task_claimed = True
        rocm, assigned = observe_devices(os.environ, plan)
        selected = selected_devices(plan, task, assigned)
        preflight = {
            "binding": input_binding(report),
            "observation_id": report["observation_id"],
            "scheduler": scheduler,
            "role": plan["tasks"][task]["role"],
            "runtime": report["runtime"],
            "source": report["source"],
            "parent": report["parent"],
            "assigned_devices": assigned,
            "selected_devices": selected,
            "rocm": rocm,
            "inherited_selectors": {
                key: os.environ[key]
                for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
                if key in os.environ
            },
        }
        write_report(task_dir / "preflight.json", preflight)
        inspector = CompletionInspector(report)
        preflights = {}
        if coordinator:
            for index in range(plan["nodes"]):
                preflights[index] = bound_record(control / "tasks" / str(index) / "preflight.json")
            validate_preflights(preflights, bootstrap, plan)
            endpoint = f"{preflights[0]['scheduler']['node_name']}:{scheduler['rdzv_port']}"
            socket.getaddrinfo(preflights[0]["scheduler"]["node_name"], scheduler["rdzv_port"], type=socket.SOCK_STREAM)
            launch = {
                "binding": input_binding(report),
                "observation_id": report["observation_id"],
                "step": bootstrap["step"],
                "rdzv_endpoint": endpoint,
                "tasks": [
                    {
                        "task": index,
                        "hostname": row["scheduler"]["hostname"],
                        "role": row["role"],
                        "trainer_ranks": plan["tasks"][index]["trainer_ranks"],
                        "preflight": pin(control / "tasks" / str(index) / "preflight.json"),
                        "commands": commands(
                            directory,
                            plan,
                            index,
                            row["runtime"]["python_executable"],
                            endpoint,
                            report["observation_id"],
                        ),
                    }
                    for index, row in preflights.items()
                ],
            }
            write_report(control / "launch.json", launch)
        launch = bound_record(control / "launch.json")
        report["launch"] = pin(control / "launch.json")
        need(
            launch["step"] == bootstrap["step"] and len(launch["tasks"]) == plan["nodes"],
            "Launch step or task count differs",
        )
        preflights = {
            index: bound_record(control / "tasks" / str(index) / "preflight.json") for index in range(plan["nodes"])
        }
        validate_preflights(preflights, bootstrap, plan)
        exact_tasks()
        if "nccl" in plan:
            validate_service_host(
                f"http://{plan['nccl']['host']}:{plan['nccl']['port']}/v1", preflights[0]["scheduler"]
            )
            need(
                plan["nccl"]["port"] != scheduler["rdzv_port"],
                "NCCL weight rendezvous cannot reuse the trainer process-group port",
            )
        endpoint = f"{preflights[0]['scheduler']['node_name']}:{scheduler['rdzv_port']}"
        need(launch["rdzv_endpoint"] == endpoint, "Trainer rendezvous differs from observed task zero")
        socket.getaddrinfo(preflights[0]["scheduler"]["node_name"], scheduler["rdzv_port"], type=socket.SOCK_STREAM)
        for index, placement_record in enumerate(launch["tasks"]):
            need(
                placement_record["task"] == index
                and placement_record["role"] == plan["tasks"][index]["role"]
                and placement_record["trainer_ranks"] == plan["tasks"][index]["trainer_ranks"]
                and placement_record["hostname"] == preflights[index]["scheduler"]["hostname"]
                and placement_record["preflight"] == pin(control / "tasks" / str(index) / "preflight.json")
                and placement_record["commands"]
                == commands(
                    directory,
                    plan,
                    index,
                    preflights[index]["runtime"]["python_executable"],
                    endpoint,
                    report["observation_id"],
                ),
                "Frozen task placement differs from its observed worker",
            )
        placement = launch["tasks"][task]
        expected_commands = commands(
            directory,
            plan,
            task,
            report["runtime"]["python_executable"],
            launch["rdzv_endpoint"],
            report["observation_id"],
        )
        need(
            placement["task"] == task
            and placement["hostname"] == scheduler["hostname"]
            and placement["preflight"] == pin(task_dir / "preflight.json")
            and placement["commands"] == expected_commands,
            "Frozen local placement differs",
        )
        local = LocalProcesses(task_dir)

        def start(name):
            component = service_component(name)
            from prime_rl.utils.process import (
                DEFAULT_COMMON_ENV_VARS,
                DEFAULT_INFERENCE_ENV_VARS,
                DEFAULT_TRAINER_ENV_VARS,
            )

            defaults = {
                "trainer": DEFAULT_TRAINER_ENV_VARS,
                "inference": DEFAULT_INFERENCE_ENV_VARS,
                "orchestrator": {},
                "judge": DEFAULT_INFERENCE_ENV_VARS,
            }[component]
            environment = {
                **os.environ,
                **DEFAULT_COMMON_ENV_VARS,
                **defaults,
                **configs[component].env_vars,
                **child_gpu_environment(selected[name], rocm=rocm),
                "PRIME_RL_OBSERVATION_DIR": report["observation_directory"],
                "PRIME_RL_OBSERVATION_ID": report["observation_id"],
                "PRIME_RL_OBSERVATION_REQUIRED": "1",
                "PRIME_RL_PREPARED_WORKER": json.dumps(
                    {"task": task, "step": bootstrap["step"], "observation_id": report["observation_id"]}
                ),
            }
            if "recovery" in plan and component in {"trainer", "orchestrator"}:
                from prime_rl.utils.checkpoint_recovery import ENV as RECOVERY_ENV

                environment[RECOVERY_ENV] = json.dumps(pin(directory / "recovery.json"))
            if component in {"inference", "orchestrator", "judge"}:
                environment.update(NO_PROXY="*", no_proxy="*")
            if name == "judge":
                environment = {
                    key: value
                    for key, value in environment.items()
                    if not key.startswith(("PRIME_RL_OBSERVATION_", "PRIME_RL_PREPARED_"))
                }
            local.start(name, expected_commands[name], environment)

        services = {}
        for policy in policy_services(plan):
            if policy["task"] == task:
                validate_service_host(policy["endpoint"], scheduler, local=coordinator)
                start(policy["name"])
                while True:
                    tick()
                    engine = policy_ready(policy["endpoint"], report, local.children[policy["name"]]["owner"])
                    if engine:
                        services[policy["name"]] = {**engine, "endpoint": policy["endpoint"]}
                        break
                    time.sleep(0.1)
        if "judge" in selected:
            validate_service_host(plan["judge"]["endpoint"], scheduler, local=single_node(plan))
            start("judge")
            while not judge_ready(plan["judge"], local.children["judge"]["owner"]):
                tick()
                time.sleep(0.1)
            services["judge"] = {"endpoint": plan["judge"]["endpoint"], "model": plan["judge"]["model"]}
        if task in service_tasks(plan):
            write_report(
                task_dir / "services-ready.json",
                {
                    "binding": input_binding(report),
                    "observation_id": report["observation_id"],
                    "launch": report["launch"],
                    "services": services,
                },
            )
        if coordinator:
            service_records = {}
            service_documents = {}
            for index in service_tasks(plan):
                service_record = bound_record(control / "tasks" / str(index) / "services-ready.json")
                need(service_record["launch"] == report["launch"], "Services ready for a different launch")
                expected_services = {name for name in launch["tasks"][index]["commands"] if is_service(name)}
                need(set(service_record["services"]) == expected_services, "Service readiness roster differs")
                expected_endpoints = {p["name"]: p["endpoint"] for p in policy_services(plan) if p["task"] == index}
                if plan.get("judge", {}).get("task") == index:
                    expected_endpoints["judge"] = plan["judge"]["endpoint"]
                    need(
                        service_record["services"]["judge"]["model"] == plan["judge"]["model"],
                        "Judge readiness model differs",
                    )
                need(
                    {name: row["endpoint"] for name, row in service_record["services"].items()} == expected_endpoints,
                    "Service readiness endpoints differ",
                )
                need(
                    all(
                        row["frontend"]["host"] == preflights[index]["scheduler"]["hostname"]
                        for name, row in service_record["services"].items()
                        if name != "judge"
                    ),
                    "Service frontend differs from its observed task host",
                )
                service_documents[index] = service_record
                service_records.update(service_record["services"])
            engines = [row["engine_id"] for name, row in service_records.items() if name != "judge"]
            need(len(engines) == len(set(engines)) == len(policy_services(plan)), "Policy engine roster differs")
            tick()
            start("orchestrator")
            write_report(
                control / "ready.json",
                {
                    "binding": input_binding(report),
                    "observation_id": report["observation_id"],
                    "launch": report["launch"],
                },
            )
            if task in trainer_tasks(plan):
                start("trainer")
            while not local.finished("orchestrator") or (task in trainer_tasks(plan) and not local.finished("trainer")):
                tick()
                time.sleep(0.1)
            for index in trainer_tasks(plan):
                if index != task:
                    bound_record(control / "tasks" / str(index) / "lifecycle.json")
            # Durable closure and acknowledgement, not a status response, authorize policy termination.
            owners = {
                (row["frontend"]["host"], row["frontend"]["pid"])
                for name, row in service_records.items()
                if name != "judge"
            }
            orchestrator_owners = {(socket.gethostname(), pid) for pid in local.children["orchestrator"]["owner"].known}
            owners.update(orchestrator_owners)
            closure_deadline = time.monotonic() + plan.get("observation_timeout_seconds", 30)
            while True:
                tick()
                need(time.monotonic() < closure_deadline, "Terminal receipt visibility exceeded the observation budget")
                proof = terminal_service_receipts(report, service_records, owners, orchestrator_owners)
                if proof is not None:
                    break
                time.sleep(0.1)
            tick()
            write_report(
                control / "services-closed.json",
                {
                    "binding": input_binding(report),
                    "observation_id": report["observation_id"],
                    "launch": report["launch"],
                    "engines": engines,
                    "terminal_receipts": proof,
                },
            )
            for name in local.children:
                if is_service(name):
                    local.stop(name, intentional=True)
            publish_lifecycle(None)
        elif task in trainer_tasks(plan):
            ready = bound_record(control / "ready.json")
            need(ready["launch"] == report["launch"], "Ready barrier has a different launch")
            start("trainer")
            while not local.finished("trainer"):
                tick()
                time.sleep(0.1)
            publish_lifecycle(None)
        else:
            closed = bound_record(control / "services-closed.json")
            need(closed["launch"] == report["launch"], "Service shutdown belongs to a different launch")
            need(
                all(row["engine_id"] in closed["engines"] for name, row in services.items() if name != "judge"),
                "Service shutdown omits a locally owned engine",
            )
            for name in local.children:
                local.stop(name, intentional=True)
            publish_lifecycle(None)
        if coordinator:
            if report.get("judge_parent") is not None:
                need(
                    inventory(plan["judge"]["model"]) == report["judge_parent"], "Judge model changed during execution"
                )
            lifecycles = {
                index: bound_record(control / "tasks" / str(index) / "lifecycle.json") for index in range(plan["nodes"])
            }
            exact_tasks()
            task_receipts = []
            for index in range(plan["nodes"]):
                path = control / "tasks" / str(index)
                preflights[index]["_pin"] = pin(path / "preflight.json")
                need(
                    preflights[index]["_pin"] == launch["tasks"][index]["preflight"],
                    "Worker preflight changed after launch",
                )
                preflights[index]["commands"] = launch["tasks"][index]["commands"]
                receipt = {
                    "task": index,
                    "preflight": preflights[index]["_pin"],
                    "lifecycle": pin(path / "lifecycle.json"),
                }
                if index in service_tasks(plan):
                    receipt["services_ready"] = pin(path / "services-ready.json")
                    need(
                        read_record(path / "services-ready.json") == service_documents[index],
                        "Service readiness changed during execution",
                    )
                task_receipts.append(receipt)
            owners = rank_ownership(preflights, lifecycles, plan, report["observation_id"])
            report["task_receipts"] = task_receipts
            lifecycle = {
                "outcome": "awaiting_independent_completion_checks",
                "native_exit_code": 0,
                "owned_processes_stopped": True,
                "cleanup_error": None,
                "final_drain_error": None,
                "reason": "All task-local component trees stopped",
                "task_receipts": task_receipts,
                "launch": report["launch"],
                "binding": input_binding(report),
                "observation_id": report["observation_id"],
            }
            write_report(directory / "run-lifecycle.json", lifecycle)
            report["lifecycle"] = pin(directory / "run-lifecycle.json")
            need(
                pin(control / "bootstrap.json") == report["bootstrap"]
                and pin(control / "launch.json") == report["launch"],
                "Bootstrap or launch changed during execution",
            )
            for row in task_receipts:
                for key in ("preflight", "lifecycle", *(["services_ready"] if "services_ready" in row else [])):
                    need(pin(row[key]["path"]) == row[key], "Task evidence changed during collection")
            observation = bounded_observation(report)
            from prime_rl.utils.rl_observation import consistency_engines

            need(
                set(consistency_engines(observation["request_consistency"])) == set(engines),
                "Final policy engine roster differs from startup",
            )
            collect_completion(report, lifecycle, rank_owners=owners, observation=observation)
            need(not interrupted, f"Coordinator received signal {interrupted}")
            inspector.scan()
            write_report(output, report)
        else:
            while True:
                tick()
                result = read_record(output)
                need(result["observation_id"] == report["observation_id"], "Global completion identity differs")
                if result["status"] == "completed" or result["failure"] is not None:
                    need(result["status"] == "completed", f"Coordinator failed: {result['failure']}")
                    return result
                time.sleep(0.1)
    except Exception as error:
        report["failure"] = f"{type(error).__name__}: {error}"
        report["status"] = "failed"

        def cleanup_error(operation, error):
            report["failure"] += f"; {operation}: {type(error).__name__}: {error}"

        if task_claimed:
            try:
                write_report(
                    task_dir / "failure.json",
                    {
                        "task": task,
                        "observation_id": report["observation_id"],
                        "binding": input_binding(report),
                        "failure": report["failure"],
                    },
                )
            except Exception as secondary:
                cleanup_error("Failure publication failed", secondary)
            if local is not None and not receipt_written:
                for name in local.children:
                    try:
                        local.stop(name)
                    except Exception as secondary:
                        local.children[name]["cleanup_error"] = f"{type(secondary).__name__}: {secondary}"
                    if local.children[name]["cleanup_error"] is not None:
                        report["failure"] += f"; {name} cleanup: {local.children[name]['cleanup_error']}"
            if not receipt_written:
                try:
                    publish_lifecycle(report["failure"])
                except Exception as secondary:
                    cleanup_error("Lifecycle publication failed", secondary)
            try:
                shared_launch = failed_launch(directory, report)
                if shared_launch is not None:
                    return finish_failed_components(directory, report, task, shared_launch)
            except Exception as secondary:
                cleanup_error("Failed cleanup barrier failed", secondary)
        if coordinator_claimed:
            try:
                write_report(output, report)
            except Exception as secondary:
                cleanup_error("Final failure publication failed", secondary)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return report
