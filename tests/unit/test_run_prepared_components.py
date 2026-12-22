"""CPU process simulations of the fixed worker protocol; no GPU/Slurm qualification."""

import copy
import json
import multiprocessing
import os
import signal
import socket
import sys
import time
from pathlib import Path

import pytest

from prime_rl.utils import run_prepared_components as components
from prime_rl.utils.rl_observation import read_journals
from prime_rl.utils.run_prepared import join_completion
from tests.unit.test_component_plan import documents, native_config_documents, prepare_documents  # noqa: F401
from tests.unit.test_native_bf16 import completion_rows, recipe  # noqa: F401

SCRIPT = """
import json, os, socket, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from test_rl_observation import model_worker, record_request, record_batch, sample
from prime_rl.utils import rl_observation as obs
socket.gethostname = lambda: os.environ["SLURMD_NODENAME"]
root, role, fault = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
report = json.loads((root / "run-completion.json").read_text())
plan = report["plan"]
if report["configured"].get("native_bf16") and role != "orchestrator":
    from native_bf16_component_shim import main
    main(root, role, fault, report)
    sys.exit(0)
if role == "inference":
    if fault == "policy_exit":
        sys.exit(17)
    from urllib.parse import urlsplit
    class Status(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"mode":"request_drain", "state":"open", "engine_id":engine}).encode())
        def log_message(self, *args): pass
    server = HTTPServer(("127.0.0.1", urlsplit(plan["policy_endpoint"]).port), Status)
    model_root = root / "fixture-model"
    model_root.mkdir()
    worker, model, source = model_worker(model_root)
    state = obs.worker_state(worker)
    engine = str(uuid.uuid4())
    physical = {"rank":0, "tensor_parallel_size":1, "generation":0,
                "checkpoint_sha256":state["checkpoint"]["content_sha256"],
                "weight_dir":state["checkpoint"]["directory"], "reload_id":None, "complete":True, "owner":engine}
    initial = obs.emit("request_consistency_initialized", engine_id=engine,
                      weight_update_consistency="request_drain", workers=[physical], observed_workers=[state])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    while not (root / "go").exists(): time.sleep(.01)
    for step in range(1, plan["max_steps"] + 1):
        record_request(worker, sample(), identity=f"request-{step}", consistency={
            "weight_update_consistency":"request_drain", "consistency_generation":0, "consistency_engine_id":engine})
        record_batch(step, [sample()])
    close_id = str(uuid.uuid4())
    receipt = obs.emit("request_consistency_closed", engine_id=engine, close_id=close_id, generation=0,
                       previous_reload_receipt=initial, weight_update_consistency="request_drain")
    (root / "ack.json").write_text(json.dumps({"engine_id":engine, "close_id":close_id,
                                              "generation":0, "closure_receipt":receipt}))
    while True: time.sleep(.1)
elif role == "orchestrator":
    if fault == "slow_orchestrator": time.sleep(1.25)
    (root / "go").touch()
    while not (root / "ack.json").exists(): time.sleep(.01)
    obs.emit("request_consistency_close_acknowledged", **json.loads((root / "ack.json").read_text()))
else:
    task = int(os.environ["SLURM_PROCID"])
    rank = task
    os.environ.update(LOCAL_RANK="0", LOCAL_WORLD_SIZE="1")
    if fault in {"hang", "signal"}:
        while True: time.sleep(.1)
    if fault == "trainer_exit": sys.exit(23)
    common = {"rank":rank, "world_size":plan["trainer_world_size"]}
    obs.emit("prepared_trainer_started", parent=report["parent"]["directory"],
             trainer_module=report["runtime"]["module_origins"]["prime_rl.trainer.rl.train"],
             python_executable=report["runtime"]["python_executable"], python_prefix=report["runtime"]["python_prefix"],
             prepared_worker=obs.prepared_worker_identity(), **common)
    time.sleep(.15)
    for step in range(1, plan["max_steps"] + 1):
        obs.emit("prepared_trainer_optimizer_step", step=step, **common)
    for kind, key in [("checkpoint", "checkpoint_path"), ("export", "export_path")]:
        path = Path(report["configured"][key])
        path.mkdir(parents=True, exist_ok=True)
        if task == 0:
            if kind == "checkpoint":
                (path / ".metadata").write_bytes(b"CPU fixture metadata")
                (path / "rank0.distcp").write_bytes(b"CPU fixture checkpoint")
            else:
                (path / "model.safetensors").write_bytes(b"CPU fixture export")
                (path / "config.json").write_text('{}')
        obs.emit("prepared_trainer_final_" + kind, step=plan["max_steps"], path=str(path), **common)
"""


def simulation_worker(output, script, task, nodes, fault):
    # Simulated site/GPU adapters and CPU entrypoints; all barriers, owned process
    # supervision, native journals, rank joins and artifact collection are real.
    hostname = f"127.0.0.{task + 1}"
    os.environ.update(
        SLURM_PROCID=str(task),
        SLURM_NODEID=str(task),
        SLURM_LOCALID="0",
        SLURM_NTASKS=str(nodes),
        SLURM_STEP_NUM_NODES=str(nodes),
        SLURM_JOB_ID="123",
        SLURM_STEP_ID="4",
        SLURMD_NODENAME=hostname,
        PRIME_RL_TRAINER_RDZV_PORT="29531",
    )
    os.environ["PYTHONPATH"] = os.pathsep.join(
        (str(Path(__file__).parent.resolve()), str(Path(__file__).resolve().parents[2]), os.environ["PYTHONPATH"])
    )
    socket.gethostname = lambda: hostname
    components.observe_devices = lambda environment, plan: (False, list(range(plan["gpus_per_node"])))
    os.environ["VLLM_ROCM_USE_SKINNY_GEMM"] = "1"
    os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"

    def cpu_commands(directory, plan, index, python, endpoint, observation_id):
        roles = ["trainer"] if index < plan["trainer_nodes"] else ["inference", "orchestrator"]
        return {role: [python, str(script), str(directory), role, fault] for role in roles}

    components.commands = cpu_commands
    report = components.run_components(output, 6 if fault in {"hang", "missing"} else 30)
    (output / f"result-{task}.json").write_text(json.dumps(report))


@pytest.mark.parametrize(
    "trainers,fault,native_gpus",
    [
        (1, "none", 0),
        (2, "none", 0),
        (1, "trainer_exit", 0),
        (1, "policy_exit", 0),
        (1, "hang", 0),
        (1, "missing", 0),
        (1, "signal", 0),
        (1, "none", 4),
        (2, "none", 2),
        (1, "missing_forward", 1),
        (1, "wrong_provider", 1),
        (1, "wrong_rank_owner", 1),
        (1, "no_reload", 1),
    ],
)
def test_real_worker_barriers_process_lifecycle_and_completion(
    documents,  # noqa: F811
    recipe,  # noqa: F811
    tmp_path,
    trainers,
    fault,
    native_gpus,
):
    if native_gpus:
        from tests.unit.inference.test_request_consistency_integration import checkpoint

        completion_rows(recipe)
        native_config_documents(documents, recipe)
        documents["trainer"]["max_steps"] = documents["orchestrator"]["max_steps"] = 7
        parent = checkpoint(tmp_path, "parent", b"initial")
    else:
        parent = tmp_path / "parent"
        parent.mkdir()
        (parent / "config.json").write_text("{}")
        (parent / "model.safetensors").write_bytes(b"CPU parent fixture")
    gpus = native_gpus or 1
    documents["deployment"].update(num_train_nodes=trainers, gpus_per_node=gpus)
    documents["orchestrator"]["num_train_workers"] = trainers * gpus
    for name in ("trainer", "orchestrator", "inference"):
        documents[name]["model"]["name"] = str(parent)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    documents["inference"]["server"] = {"port": port}
    documents["orchestrator"]["model"]["client"]["base_url"] = [f"http://127.0.0.1:{port}/v1"]
    output, _, _ = prepare_documents(documents, tmp_path, pin_parent=True)
    script = tmp_path / "cpu_components.py"
    script.write_text(SCRIPT)
    context = multiprocessing.get_context("fork")
    tasks = [trainers] if fault == "missing" else list(range(trainers + 1))
    workers = [
        context.Process(target=simulation_worker, args=(output, script, task, trainers + 1, fault)) for task in tasks
    ]
    try:
        for worker in workers:
            worker.start()
        deadline = time.monotonic() + 45
        if fault in {"hang", "missing"}:
            while not (output / "component-execution/bootstrap.json").exists():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            active = json.loads((output / "run-completion.json").read_text())
            assert active["status"] == "incomplete" and active["failure"] is None
        if fault == "signal":
            while not (output / "component-execution/tasks/0/trainer.log").exists():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            os.kill(workers[0].pid, signal.SIGTERM)
        for worker in workers:
            worker.join(max(0, deadline - time.monotonic()))
            assert not worker.is_alive(), "Worker escaped the bounded process simulation"
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join(2)
    result = json.loads((output / "run-completion.json").read_text())
    if fault == "none":
        assert result["status"] == "completed", result["failure"]
        assert len(result["task_receipts"]) == trainers + 1
        assert result["updates"]["ranks"] == list(range(trainers * gpus))
        assert not result["qualified"] and not result["optimizer_completion_verified"]
        if native_gpus:
            assert result["configured"]["native_bf16"] == recipe
            assert result["native_bf16"]["requested_generations"] == [0, 1]
            assert result["native_bf16"]["qualification"] == "unassessed"
            assert len(result["updates"]["receipts"]) == trainers * gpus * 7
            assert json.loads((output / "sampler-environment.json").read_text()) == dict(
                before="1", selected="0", devices="0", blas_environment="1"
            )
        lifecycles = [json.loads(Path(row["lifecycle"]["path"]).read_text()) for row in result["task_receipts"]]
        assert lifecycles[-1]["components"]["inference"]["intentional_shutdown"] is True
        assert all(item["owned_processes_stopped"] for row in lifecycles for item in row["components"].values())
        records = {
            row["task"]: json.loads(Path(row["preflight"]["path"]).read_text()) for row in result["task_receipts"]
        }
        bootstrap = json.loads(Path(result["bootstrap"]["path"]).read_text())
        components.validate_preflights(records, bootstrap, result["plan"])
        launch = json.loads(Path(result["launch"]["path"]).read_text())
        for receipt in result["task_receipts"]:
            index = receipt["task"]
            records[index]["_pin"] = receipt["preflight"]
            records[index]["commands"] = launch["tasks"][index]["commands"]
        owners = components.rank_ownership(
            records, dict(enumerate(lifecycles)), result["plan"], result["observation_id"]
        )
        rows = read_journals(result["observation_directory"])
        join_completion(rows, result["observation_id"], result["configured"], rank_owners=owners)
        for field, value in [("task", 99), ("local_rank", False), ("pid_start_ticks", 0)]:
            invalid_rows = copy.deepcopy(rows)
            started = next(row for row in invalid_rows if row["event"] == "prepared_trainer_started")
            started["payload"]["prepared_worker"][field] = value
            with pytest.raises(ValueError, match="observed task/process placement"):
                join_completion(invalid_rows, result["observation_id"], result["configured"], rank_owners=owners)
        for change in ("stale", "duplicate_host", "missing"):
            invalid = copy.deepcopy(records)
            if change == "stale":
                invalid[0]["observation_id"] = "old-attempt"
            elif change == "duplicate_host":
                invalid[0]["scheduler"]["hostname"] = invalid[trainers]["scheduler"]["hostname"]
            else:
                invalid.pop(0)
            with pytest.raises(ValueError):
                components.validate_preflights(invalid, bootstrap, result["plan"])
    else:
        assert result["status"] == "failed" and result["failure"]
        assert not result["qualified"]
        expected_failure = {
            "missing_forward": "forward receipts are unpaired",
            "wrong_provider": "provider differs",
            "wrong_rank_owner": "observed task/process placement",
            "no_reload": "requires a reloaded sampler",
        }.get(fault)
        if expected_failure:
            assert expected_failure in result["failure"]
        for path in (output / "component-execution/tasks").glob("*/lifecycle.json"):
            for item in json.loads(path.read_text())["components"].values():
                assert item["owned_processes_stopped"] and item["cleanup_error"] is None


def test_local_process_cleanup_tracks_detached_children_and_failure(tmp_path):
    processes = components.LocalProcesses(tmp_path)
    code = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'],start_new_session=True); time.sleep(30)"
    processes.start("trainer", [sys.executable, "-c", code], os.environ)
    until = time.monotonic() + 3
    while len(processes.children["trainer"]["owner"].refresh()) < 2:
        assert time.monotonic() < until
        time.sleep(0.01)
    processes.stop("trainer")
    receipt = processes.receipt()["trainer"]
    assert receipt["owned_processes_stopped"] and len(receipt["owned_processes"]) == 2
    assert receipt["cleanup_error"] is None
    assert receipt["exit_code"] == -signal.SIGTERM


def test_scheduler_and_static_command_contract():
    plan = {
        "nodes": 3,
        "trainer_nodes": 2,
        "gpus_per_node": 3,
        "tasks": [
            {"task": 0, "trainer_ranks": [0, 1, 2]},
            {"task": 1, "trainer_ranks": [3, 4, 5]},
            {"task": 2, "trainer_ranks": []},
        ],
        "policy_endpoint": "http://127.0.0.1:8000/v1",
    }
    environment = dict(
        SLURM_PROCID="1",
        SLURM_NODEID="1",
        SLURM_LOCALID="0",
        SLURM_NTASKS="3",
        SLURM_STEP_NUM_NODES="3",
        SLURM_JOB_ID="10",
        SLURM_STEP_ID="2",
        SLURMD_NODENAME="node-b",
        PRIME_RL_TRAINER_RDZV_PORT="29531",
    )
    observed = components.scheduler_identity(environment, plan, "node-b.cluster")
    assert observed["task"] == 1 and observed["restart_count"] == 0
    command = components.commands(Path("/prepared"), plan, 1, "/python", "node-a:29531", "attempt")["trainer"]
    assert {"--nnodes=2", "--nproc-per-node=3", "--node-rank=1", "--rdzv-backend=static", "--max-restarts=0"} <= set(
        command
    )
    from torch.distributed.run import get_args_parser

    parsed = get_args_parser().parse_args(command[3:])
    assert parsed.node_rank == 1 and parsed.rdzv_backend == "static" and parsed.max_restarts == 0
    for name, value in [
        ("SLURM_NODEID", "0"),
        ("SLURM_LOCALID", "1"),
        ("SLURM_NTASKS", "2"),
        ("SLURMD_NODENAME", "foreign"),
        ("PRIME_RL_TRAINER_RDZV_PORT", "80"),
    ]:
        with pytest.raises(ValueError):
            components.scheduler_identity({**environment, name: value}, plan, "node-b.cluster")


def managed_services_worker(output, script, task, nodes, fault):
    hostname = f"127.0.0.{task + 1}"
    rdzv_port = 29531
    if nodes == 1:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            rdzv_port = listener.getsockname()[1]
    os.environ.update(
        SLURM_PROCID=str(task),
        SLURM_NODEID=str(task),
        SLURM_LOCALID="0",
        SLURM_NTASKS=str(nodes),
        SLURM_STEP_NUM_NODES=str(nodes),
        SLURM_JOB_ID="123",
        SLURM_STEP_ID="4",
        SLURMD_NODENAME=hostname,
        PRIME_RL_TRAINER_RDZV_PORT=str(rdzv_port),
    )
    os.environ["PYTHONPATH"] = os.pathsep.join(
        (str(Path(__file__).parent.resolve()), str(Path(__file__).resolve().parents[2]), os.environ["PYTHONPATH"])
    )
    socket.gethostname = lambda: hostname
    resolve = socket.getaddrinfo
    socket.getaddrinfo = lambda host, *args, **kwargs: resolve(
        f"127.0.0.{nodes}" if host == "judge-fixture" else "127.0.0.3" if host == "policy-fixture" else host,
        *args,
        **kwargs,
    )
    components.observe_devices = lambda environment, plan: (False, list(range(plan["gpus_per_node"])))

    production_commands = components.commands

    def cpu_commands(directory, plan, index, python, endpoint, observation_id):
        names = components.selected_devices(plan, index, list(range(plan["gpus_per_node"])))
        if plan.get("layout") == "single_node":
            original = production_commands(directory, plan, index, python, endpoint, observation_id)
            assert set(original) == set(names)
            actual = {}
            for name, argv in original.items():
                if name == "trainer":
                    boundary = argv.index("prime_rl.trainer.rl.train") - 1
                    assert argv[boundary] == "-m"
                    assert "--nproc-per-node=4" in argv and "--nnodes=1" in argv
                    actual[name] = [*argv[:boundary], str(script), str(directory), name, fault]
                else:
                    assert argv[:2] == [python, "-m"]
                    actual[name] = [python, str(script), str(directory), name, fault]
            (directory / "production-commands.json").write_text(json.dumps(original))
            return actual
        return {name: [python, str(script), str(directory), name, fault] for name in names}

    components.commands = cpu_commands
    result = components.run_components(output, 45 if nodes == 1 else 20)
    (output / f"result-{task}.json").write_text(json.dumps(result))


@pytest.mark.parametrize(
    "fault,colocated",
    [
        *[
            (name, False)
            for name in ("none", "remote", "judge_exit", "replica_exit", "replica_late_exit", "slow_orchestrator")
        ],
        *[
            (name, True)
            for name in ("none", "judge_exit", "replica_exit", "replica_late_exit", "trainer_exit", "orchestrator_exit")
        ],
    ],
)
def test_managed_services_real_process_readiness_and_cleanup(
    documents, tmp_path, fault, colocated, policy_count=2, managed_judge=True  # noqa: F811
):
    documents["deployment"].update(
        num_train_nodes=1, gpus_per_node=2, num_infer_replicas=policy_count, policy_replicas_per_node=2
    )
    if fault == "slow_orchestrator":
        documents["deployment"]["observation_timeout_seconds"] = 1.0
    documents["orchestrator"]["num_train_workers"] = 2
    documents["orchestrator"]["model"]["client"]["request_drain_replicas"] = policy_count
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "config.json").write_text("{}")
    (parent / "model.safetensors").write_bytes(b"CPU service fixture")
    for role in ("trainer", "orchestrator", "inference"):
        documents[role]["model"]["name"] = str(parent)
    sockets = [socket.socket() for _ in range(3)]
    try:
        sockets[0].bind(("127.0.0.1", 0))
        port = sockets[0].getsockname()[1]
        sockets[1].bind(("127.0.0.1", port + 1))
        sockets[2].bind(("127.0.0.1", 0))
        judge_port = sockets[2].getsockname()[1]
    finally:
        for item in sockets:
            item.close()
    documents["inference"]["server"] = {"port": port, "host": "0.0.0.0"}
    documents["orchestrator"]["model"]["client"]["base_url"] = [
        f"http://127.0.0.1:{port + n}/v1" for n in range(policy_count)
    ]
    if fault == "remote":
        documents["deployment"]["policy_replicas_per_node"] = 1
        documents["orchestrator"]["model"]["client"]["base_url"][1] = f"http://policy-fixture:{port}/v1"
    nodes = 4 if fault == "remote" else 3
    documents["judge"] = {
        "api_server_count": 1,
        "model": {"name": str(parent), "max_model_len": 128, "dtype": "bfloat16"},
        "server": {"port": judge_port},
    }
    documents["orchestrator"]["train"]["env"].append(
        {
            "id": "rubric-judge-env",
            "args": {
                "custom_rm": True,
                "judge_model_path": str(parent),
                "rm_server_url": f"http://judge-fixture:{judge_port}",
            },
        }
    )
    if colocated:
        nodes = 1
        documents["deployment"] = dict(
            type="single_node", gpus_per_node=8, num_train_gpus=4, num_infer_gpus=policy_count, num_rm_gpus=2
        )
        documents["orchestrator"]["num_train_workers"] = 4
        documents["judge"]["parallel"] = {"tp": 2, "dp": 1}
        documents["judge"]["data_parallel_rpc_port"] = 13347
        documents["orchestrator"]["train"]["env"][-1]["args"]["rm_server_url"] = f"http://127.0.0.1:{judge_port}"
    if not managed_judge:
        documents.pop("judge")
        documents["orchestrator"]["train"]["env"].pop()
        documents["deployment"].pop("num_rm_gpus")
    output, _, _ = prepare_documents(documents, tmp_path, pin_parent=True)
    source = SCRIPT.replace(
        'if role == "inference":',
        'if role.startswith("inference"):\n    policy = next(p for p in plan["policies"] if p["name"] == role)\n    if fault == "replica_exit" and role == "inference-1": sys.exit(19)',
    )
    source = source.replace('urlsplit(plan["policy_endpoint"]).port', 'policy["port"]')
    source = source.replace(
        'HTTPServer(("127.0.0.1", policy["port"])',
        'HTTPServer(("127.0.0.3" if policy["task"] == 2 else "127.0.0.1", policy["port"])',
    )
    source = source.replace(
        'for step in range(1, plan["max_steps"] + 1):',
        'if fault == "replica_late_exit" and role == "inference-1": sys.exit(21)\n    for step in range(1, plan["max_steps"] + 1):',
    )
    source = source.replace('root / "fixture-model"', 'root / ("fixture-model-" + role)')
    source = source.replace(
        "state = obs.worker_state(worker)",
        'worker.model_runner.model_config.model = plan["parent_directory"]\n    state = obs.worker_state(worker)',
    )
    source = source.replace('identity=f"request-{step}"', 'identity=f"request-{role}-{step}"')
    source = source.replace(
        "record_request(worker, sample(),",
        's = sample(); s.token_ids[-1] += int(role.rsplit("-", 1)[1])\n        record_request(worker, s,',
    )
    source = source.replace("record_batch(step, [sample()])", 'if role == "inference-0": record_batch(step, [s])')
    source = source.replace('root / "ack.json"', 'root / ("ack-" + role + ".json")')
    a = source.index('elif role == "orchestrator":')
    b = source.index("\nelse:\n    task = ", a)
    source = (
        source[:a]
        + """elif role == "orchestrator":
    if fault == "orchestrator_exit": sys.exit(24)
    if fault == "slow_orchestrator": time.sleep(1.25)
    (root / "go").touch()
    for policy in plan["policies"]:
        ack = root / ("ack-" + policy["name"] + ".json")
        while not ack.exists(): time.sleep(.01)
        obs.emit("request_consistency_close_acknowledged", **json.loads(ack.read_text()))
"""
        + source[b:]
    )
    source = source.replace(
        'rank = task\n    os.environ.update(LOCAL_RANK="0", LOCAL_WORLD_SIZE="1")',
        'rank = int(os.environ["SIMULATION_RANK"])\n    os.environ.update(LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(len(plan["tasks"][task]["trainer_ranks"])))',
    )
    a = source.index('if report["configured"].get("native_bf16")')
    source = (
        source[:a]
        + """if role == "judge":
    if fault == "judge_exit": sys.exit(18)
    class Judge(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers()
            self.wfile.write(json.dumps({"data":[{"id":plan["judge"]["model"]}]}).encode())
        def log_message(self, *args): pass
    from urllib.parse import urlsplit
    HTTPServer(("0.0.0.0", urlsplit(plan["judge"]["endpoint"]).port), Judge).serve_forever()
    sys.exit(0)
if role == "trainer" and "SIMULATION_RANK" not in os.environ:
    if plan.get("layout") == "single_node":
        os.environ["SIMULATION_RANK"] = os.environ["LOCAL_RANK"]
    else:
        import subprocess
        children = [subprocess.Popen([sys.executable, *sys.argv], env={**os.environ, "SIMULATION_RANK":str(rank)}) for rank in range(2)]
        sys.exit(max(child.wait() for child in children))
"""
        + source[a:]
    )
    script = tmp_path / "services.py"
    script.write_text(source)
    workers = [
        multiprocessing.get_context("fork").Process(
            target=managed_services_worker, args=(output, script, task, nodes, fault)
        )
        for task in range(nodes)
    ]
    try:
        for worker in workers:
            worker.start()
        deadline = time.monotonic() + (65 if colocated else 35)
        for worker in workers:
            worker.join(max(0, deadline - time.monotonic()))
            assert not worker.is_alive()
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join(2)
    report = json.loads((output / "run-completion.json").read_text())
    assert report["status"] == ("completed" if fault in {"none", "remote", "slow_orchestrator"} else "failed"), report[
        "failure"
    ]
    assert not report["qualified"]
    if fault in {"none", "remote", "slow_orchestrator"}:
        consistency = report["observation"]["request_consistency"]
        if policy_count > 1:
            assert len(consistency["engines"]) == policy_count
        else:
            assert "engines" not in consistency and consistency["engine_id"]
        assert report["updates"]["ranks"] == list(range(4 if colocated else 2))
    if colocated and fault == "none":
        assert len(report["task_receipts"]) == 1
        assert set(json.loads((output / "production-commands.json").read_text())) == (
            {"trainer", "orchestrator"}
            | {f"inference-{index}" for index in range(policy_count)}
            | ({"judge"} if managed_judge else set())
        )
    for path in (output / "component-execution/tasks").glob("*/lifecycle.json"):
        for component in json.loads(path.read_text())["components"].values():
            assert component["owned_processes_stopped"] and component["cleanup_error"] is None


def test_single_node_single_policy_without_judge_completes(documents, tmp_path):  # noqa: F811
    test_managed_services_real_process_readiness_and_cleanup(
        documents, tmp_path, "none", True, policy_count=1, managed_judge=False
    )


def test_terminal_gate_requires_acknowledgement_from_owned_orchestrator(tmp_path, monkeypatch):
    import uuid

    from prime_rl.utils import rl_observation as obs

    directory = tmp_path / "journals"
    identity, engine, close_id = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
    monkeypatch.setenv(obs.ENV, str(directory))
    monkeypatch.setenv(obs.ID_ENV, identity)
    host, frontend_pid = socket.gethostname(), os.getpid()
    closure = obs.emit("request_consistency_closed", _durable=True, engine_id=engine, close_id=close_id, generation=0)
    # Synthetic process-identity port; real native journal serialization and gate.
    monkeypatch.setattr(obs.os, "getpid", lambda: frontend_pid + 1)
    acknowledgement = obs.emit(
        "request_consistency_close_acknowledged",
        _durable=True,
        engine_id=engine,
        close_id=close_id,
        generation=0,
        closure_receipt=closure,
    )
    report = {"observation_directory": str(directory), "observation_id": identity}
    services = {"inference": {"engine_id": engine, "frontend": {"host": host, "pid": frontend_pid}}}
    owners = {(host, frontend_pid), (host, frontend_pid + 1)}
    assert components.terminal_service_receipts(report, services, owners, {(host, frontend_pid + 1)}) == {
        engine: {"closure": closure, "acknowledgement": acknowledgement}
    }
    with pytest.raises(ValueError, match="differs from its owned frontend"):
        components.terminal_service_receipts(report, services, owners, {(host, frontend_pid + 2)})
