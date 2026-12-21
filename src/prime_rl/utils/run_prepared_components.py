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
    from prime_rl.utils.pathing import get_ckpt_dir, get_step_path, get_weights_dir

    directory = Path(directory).resolve()
    handoff = read_record(directory / "handoff.json")
    # Confine the adapter's reads before invoking the decoder's exact-file-set check.
    names = {"bindings.json", "parent.json"} | {
        name + suffix for name in KINDS for suffix in (".template.toml", ".toml", ".effective.toml")
    }
    need(set(handoff["files"]) <= names, "Unexpected prepared component file")
    files = {name: (directory / name).read_bytes() for name in handoff["files"]}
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
    configs = {name: cls.model_validate(tomllib.loads(files[name + ".toml"].decode())) for name, cls in KINDS.items()}
    parent = inventory(plan["parent_directory"])
    need(parent == json.loads(files["parent.json"]), "Parent changed after preparation")
    checkpoint_manifest(plan["parent_directory"])
    source = source_inventory()
    need(
        all(Path(inspect.getfile(cls)).resolve().is_relative_to(source["checkout"]) for cls in KINDS.values()),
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
                for name in KINDS
            },
        },
        "source": source,
        "runtime": runtime,
        "parent": parent,
        "plan": plan,
        "configured": {
            "max_steps": steps,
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
    return report, configs


def input_binding(report):
    return {
        "prepared_handoff_sha256": report["prepared"]["handoff"]["sha256"],
        "source_content_sha256": report["source"]["content_sha256"],
        "parent_content_sha256": report["parent"]["content_sha256"],
        "plan_sha256": digest(report["plan"]),
    }


def commands(directory, plan, task, python, endpoint, observation_id):
    if task < plan["trainer_nodes"]:
        return {
            "trainer": [
                python,
                "-m",
                "torch.distributed.run",
                f"--nnodes={plan['trainer_nodes']}",
                f"--nproc-per-node={plan['gpus_per_node']}",
                f"--node-rank={task}",
                "--rdzv-backend=static",
                f"--rdzv-endpoint={endpoint}",
                f"--rdzv-id={observation_id}",
                "--max-restarts=0",
                "-m",
                "prime_rl.trainer.rl.train",
                "@",
                str(directory / "trainer.toml"),
            ]
        }
    return {
        name: [python, "-m", f"prime_rl.entrypoints.{name}", "@", str(directory / (name + ".toml"))]
        for name in ("inference", "orchestrator")
    }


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
        expected = (
            {"trainer": assigned} if task < plan["trainer_nodes"] else {"inference": assigned[:1], "orchestrator": []}
        )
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
            need(code is None or (name != "inference" and code == 0), f"{name} exited unexpectedly: {code}")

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
        with urllib.request.urlopen(url, timeout=1) as response:
            status = json.load(response)
    except (OSError, urllib.error.URLError):
        return False
    need(status.get("mode") == "request_drain", "Policy does not expose request_drain status")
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
        for row in read_journals(report["observation_directory"])
        if row["event"] == "request_consistency_initialized"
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


def bounded_observation(report):
    previous = signal.getsignal(signal.SIGALRM)

    def expired(signum, frame):
        raise TimeoutError("Final observation exceeded its 30-second drain budget")

    try:
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, 30)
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
            need(component["intentional_shutdown"] is (name == "inference"), "Unexpected requested component shutdown")
            if name == "inference":
                need(component["exit_code"] in (0, -signal.SIGTERM, -signal.SIGKILL), "Policy did not stop on request")
            else:
                need(component["exit_code"] == 0, "Component exit was unsuccessful")
        if task < plan["trainer_nodes"]:
            for local_rank, rank in enumerate(plan["tasks"][task]["trainer_ranks"]):
                result[rank] = {
                    "host": preflight["scheduler"]["hostname"],
                    "runtime": preflight["runtime"],
                    "owned_processes": components["trainer"]["owned_processes"],
                    "attribution": {
                        "task": task,
                        "local_rank": local_rank,
                        "local_world_size": plan["gpus_per_node"],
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
    coordinator = task == plan["trainer_nodes"]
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
        selected = {"trainer": assigned} if not coordinator else {"inference": assigned[:1], "orchestrator": []}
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
            from prime_rl.utils.process import (
                DEFAULT_COMMON_ENV_VARS,
                DEFAULT_INFERENCE_ENV_VARS,
                DEFAULT_TRAINER_ENV_VARS,
            )

            defaults = {
                "trainer": DEFAULT_TRAINER_ENV_VARS,
                "inference": DEFAULT_INFERENCE_ENV_VARS,
                "orchestrator": {},
            }[name]
            environment = {
                **os.environ,
                **DEFAULT_COMMON_ENV_VARS,
                **defaults,
                **configs[name].env_vars,
                **child_gpu_environment(selected[name], rocm=rocm),
                "PRIME_RL_OBSERVATION_DIR": report["observation_directory"],
                "PRIME_RL_OBSERVATION_ID": report["observation_id"],
                "PRIME_RL_OBSERVATION_REQUIRED": "1",
                "PRIME_RL_PREPARED_WORKER": json.dumps(
                    {"task": task, "step": bootstrap["step"], "observation_id": report["observation_id"]}
                ),
            }
            local.start(name, expected_commands[name], environment)

        if coordinator:
            start("inference")
            while not policy_ready(plan["policy_endpoint"], report, local.children["inference"]["owner"]):
                tick()
                time.sleep(0.1)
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
            while not local.finished("orchestrator"):
                tick()
                time.sleep(0.1)
            for index in range(plan["trainer_nodes"]):
                bound_record(control / "tasks" / str(index) / "lifecycle.json")
            # Durable closure and acknowledgement, not a status response, authorize policy termination.
            observation = bounded_observation(report)
            need(
                observation["request_consistency"].get("terminal_closure_receipt")
                and observation["request_consistency"].get("terminal_acknowledgement_receipt"),
                "Policy closure not acknowledged",
            )
            tick()
            local.stop("inference", intentional=True)
            publish_lifecycle(None)
        else:
            ready = bound_record(control / "ready.json")
            need(ready["launch"] == report["launch"], "Ready barrier has a different launch")
            start("trainer")
            while not local.finished("trainer"):
                tick()
                time.sleep(0.1)
            publish_lifecycle(None)
        if coordinator:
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
                task_receipts.append(
                    {"task": index, "preflight": preflights[index]["_pin"], "lifecycle": pin(path / "lifecycle.json")}
                )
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
                for key in ("preflight", "lifecycle"):
                    need(pin(row[key]["path"]) == row[key], "Task evidence changed during collection")
            observation = bounded_observation(report)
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
                    return result
                time.sleep(0.1)
    except Exception as error:
        report["failure"] = f"{type(error).__name__}: {error}"
        if task_claimed:
            write_report(
                task_dir / "failure.json",
                {
                    "task": task,
                    "observation_id": report["observation_id"],
                    "binding": input_binding(report),
                    "failure": report["failure"],
                },
            )
            if local is not None:
                for name in local.children:
                    local.stop(name)
            if not receipt_written:
                publish_lifecycle(report["failure"])
        if coordinator_claimed:
            report["status"] = "failed"
            write_report(output, report)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return report
