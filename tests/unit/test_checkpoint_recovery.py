"""One-rank recovery contracts. Scheduler/GPU roles are explicit CPU fixtures."""

import asyncio
import copy
import json
import multiprocessing
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from prime_rl.orchestrator.ckpt import CheckpointManager as OrchestratorCheckpoint
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.orchestrator.types import Progress as OrchestratorProgress
from prime_rl.utils import checkpoint_recovery as recovery
from prime_rl.utils import rl_observation as observation
from prime_rl.utils import run_prepared_components as components
from prime_rl.utils.component_plan import resolve_plan
from prime_rl.utils.prepare_components import prepare
from prime_rl.utils.run_prepared import join_completion, prepare_run
from prime_rl.utils.run_prepared_components import commands, input_binding, selected_devices
from tests.unit.test_component_plan import documents, native_documents, write_inputs  # noqa: F401
from tests.unit.test_native_bf16 import completion_rows, recipe  # noqa: F401


@pytest.fixture
def recovery_inputs(native_documents, tmp_path):  # noqa: F811 — pytest fixture injection
    native_documents["deployment"].update(num_train_nodes=1, gpus_per_node=1)
    native_documents["trainer"]["model"]["optim_cpu_offload"] = False
    native_documents["trainer"]["optim"] = {"lr": 0.01}
    native_documents["trainer"]["scheduler"] = {"type": "cosine", "warmup_steps": 1, "min_lr": 0.001}
    native_documents["orchestrator"]["num_train_workers"] = 1
    transfer = dict(
        type="nccl",
        host="cpu-trainer",
        port=29501,
        inference_world_size=1,
        timeout=1200,
        quantize_in_weight_transfer=False,
    )
    for name in ("trainer", "orchestrator"):
        native_documents[name].update(max_steps=8, weight_broadcast=copy.deepcopy(transfer))
        native_documents[name]["ckpt"] = dict(interval=2, keep_last="None", keep_interval="None", resume_step="None")
    native_documents["inference"]["weight_broadcast"] = {"type": "nccl"}
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "config.json").write_text("{}")
    (parent / "model.safetensors").write_bytes(b"CPU parent inventory fixture")
    for name in ("trainer", "orchestrator", "inference"):
        native_documents[name]["model"]["name"] = str(parent)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "environment.py").write_text("# Explicit CPU environment source fixture\n")
    (inputs / "data.json").write_text('["finite task fixture"]')
    declaration = tmp_path / "declaration.json"
    declaration.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "environments": {
                    "toy": {
                        "source_roots": [str(inputs / "environment.py")],
                        "data_roots": [str(inputs / "data.json")],
                        "data_identity": "verified_local_bytes",
                        "attestation": "CPU fixture coverage declared by test",
                    }
                },
            }
        )
    )
    return native_documents, declaration


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "world",
        "offload",
        "skip_optimizer",
        "skip_scheduler",
        "skip_progress",
        "skip_dataloader",
        "retain",
        "interval",
        "remote",
        "eval",
        "resume",
        "weights_only",
        "multi_run",
    ],
)
def test_recovery_capture_plan_and_refusals(recovery_inputs, fault):
    docs, declaration = recovery_inputs
    document = recovery.prepare_document(declaration)
    if fault == "world":
        docs["deployment"]["gpus_per_node"] = docs["orchestrator"]["num_train_workers"] = 2
    elif fault == "offload":
        docs["trainer"]["model"]["optim_cpu_offload"] = True
    elif fault and fault.startswith("skip_"):
        docs["trainer"]["ckpt"][fault] = True
    elif fault == "retain":
        docs["trainer"]["ckpt"]["keep_last"] = 3
    elif fault == "interval":
        docs["trainer"]["ckpt"]["interval"] = 3
    elif fault == "remote":
        docs["orchestrator"]["train"]["env"][0]["address"] = "http://remote:9000"
    elif fault == "eval":
        docs["orchestrator"]["eval"] = {"env": [{"id": "reverse-text"}]}
    elif fault == "resume":
        docs["trainer"]["ckpt"]["resume_step"] = 2
    elif fault == "weights_only":
        docs["trainer"]["ckpt"]["weights_only"] = True
    elif fault == "multi_run":
        docs["trainer"]["max_concurrent_runs"] = 2
    if fault:
        with pytest.raises(ValueError):
            resolve_plan(docs, Path("/fresh/run"), recovery=document)
    else:
        _, _, plan = resolve_plan(docs, Path("/fresh/run"), recovery=document)
        assert plan["recovery"] == {"sha256": recovery.digest(document), "resume_step": None}


def source():
    return TrainSource(
        [NS(name="toy", num_tasks=13, requires_group_scoring=False, config=NS(group_size=4, ratio=1))],
        seed=19,
        exclude_tasks={"toy": {2, 7}},
    )


def test_strict_train_source_restores_selections_and_refuses_fallbacks():
    original = source()
    for _ in range(8):
        original.next_example(4)
    state = original.state_dict()
    restored = source()
    recovery.validate_train_source(restored, state)
    restored.load_state_dict(state)
    assert [restored.next_example(4) for _ in range(35)] == [original.next_example(4) for _ in range(35)]
    for field, value in (
        ("version", 99),
        ("seed", 0),
        ("num_tasks", {"toy": 14}),
        ("orders", {"toy": [0, 0]}),
        ("cursors", {"toy": 100}),
        ("epochs", {"toy": -1}),
        ("rng_state", None),
        ("cursors", {}),
    ):
        broken = copy.deepcopy(state)
        broken[field] = value
        with pytest.raises((ValueError, TypeError)):
            recovery.validate_train_source(source(), broken)


def test_environment_identity_requires_finite_matching_info(recovery_inputs, monkeypatch, tmp_path):
    _, declaration = recovery_inputs
    document = recovery.prepare_document(declaration)
    configured = {"document": document, "sha256": recovery.digest(document)}
    monkeypatch.setenv(observation.ENV, str(tmp_path / "observations"))
    monkeypatch.setenv(observation.ID_ENV, str(uuid.uuid4()))

    async def info():
        return NS(model_dump=lambda **kwargs: {"num_tasks": env.num_tasks, "version": "fixture1"})

    env = NS(name="toy", num_tasks=13, env_client=NS(info=info))
    assert asyncio.run(recovery.environment_info(configured, [env]))["toy"]["num_tasks"] == 13
    for count in (None, 0):
        env.num_tasks = count
        with pytest.raises(ValueError, match="finite"):
            asyncio.run(recovery.environment_info(configured, [env]))
    env.num_tasks = 13
    env.name = "other"
    with pytest.raises(ValueError, match="roster"):
        asyncio.run(recovery.environment_info(configured, [env]))
    (tmp_path / "inputs/data.json").write_text('["different bytes"]')
    with pytest.raises(ValueError, match="changed"):
        recovery.verify_document(document)
    declaration.write_text('{"schema_version":1,"schema_version":1,"environments":{}}')
    with pytest.raises(ValueError, match="Duplicate"):
        recovery.prepare_document(declaration)


def test_native_and_prepared_completion_require_absolute_restored_steps(recipe):  # noqa: F811 — pytest fixture injection
    from prime_rl.utils.native_bf16_completion import join_native_completion

    rows, configured = completion_rows(recipe)
    retained = {
        "step": 2,
        "trainer": {"receipt": {"receipt": "source", "payload": {"evidence": {"progress": {"step": 2}}}}},
    }
    document = {"restore": retained}
    configured.update(max_steps=3, checkpoint_path="/checkpoint", export_path="/export", recovery=document)
    for row in rows:
        if row["event"].startswith("native_bf16_trainer_"):
            row["payload"]["step"] += 2
            load = row["payload"]["state"]["load"]
            load.update(
                kind="native_trainer_restored_checkpoint",
                checkpoint_step=2,
                recovery_sha256=recovery.digest(document),
                source_receipt="source",
                evidence={"progress": {"step": 2}},
            )
            row["payload"]["state"]["blas"]["load"] = copy.deepcopy(load)
        elif row["event"] == "prepared_trainer_optimizer_step":
            row["payload"].update(step=3, world_size=1)
        elif row["event"] == "prepared_trainer_final_export":
            row["payload"].update(step=3, world_size=1, path="/export")
    assert join_native_completion(rows, configured)["qualification"] == "unassessed"
    owner = {key: rows[0][key] for key in ("host", "pid", "observation_id")}
    rows.append(
        {
            **owner,
            "event": "prepared_trainer_started",
            "payload": {"rank": 0, "world_size": 1, "parent": "/parent"},
            "sequence": -1,
            "receipt": "started",
        }
    )
    final = next(row for row in rows if row["event"] == "prepared_trainer_final_export")
    rows.append(
        {
            **owner,
            "event": "prepared_trainer_final_checkpoint",
            "payload": {"rank": 0, "world_size": 1, "step": 3, "path": "/checkpoint"},
            "sequence": final["sequence"] - 0.5,
            "receipt": "checkpoint",
        }
    )
    result, _ = join_completion(rows, "run", configured)
    assert result["first_step"] == 3 and result["attempt_updates"] == 1 and result["steps"] == 3
    broken = copy.deepcopy(rows)
    next(row for row in broken if row["event"] == "native_bf16_trainer_loaded")["payload"]["state"]["load"]["kind"] = (
        "native_trainer_initial_parent"
    )
    with pytest.raises(ValueError, match="initial parent"):
        join_native_completion(broken, configured)
    wrong = copy.deepcopy(rows)
    next(row for row in wrong if row["event"] == "prepared_trainer_optimizer_step")["payload"]["step"] = 1
    with pytest.raises(ValueError, match="horizon"):
        join_completion(wrong, "run", configured)


def test_interval_progress_snapshot_precedes_thread_hop(tmp_path):
    from prime_rl.configs.orchestrator import CheckpointConfig
    from tests.unit.test_request_drain_shutdown import native_orchestrator_method

    async def scenario():
        entered, release = threading.Event(), threading.Event()
        manager = OrchestratorCheckpoint(tmp_path, CheckpointConfig(interval=2, resume_step=None))
        save = manager.save

        def paused_save(*args, **kwargs):
            entered.set()
            assert release.wait(5)
            save(*args, **kwargs)

        manager.save = paused_save
        owner = NS(
            config=NS(max_steps=8, ckpt=manager.config),
            ckpt_manager=manager,
            progress=OrchestratorProgress(step=3),
            train_source=source(),
            recovery=None,
        )
        method = native_orchestrator_method(
            "maybe_save_ckpt",
            {
                "time": time,
                "replace": replace,
                "get_logger": lambda: NS(info=lambda text: None),
            },
        )
        task = asyncio.create_task(method(owner, 2))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            owner.progress.step = 99
            owner.train_source.cursors["toy"] = 9
            owner.train_source.epochs["toy"] = 7
            owner.train_source.num_tasks["toy"] = 77
            owner.train_source.examples["toy"].reverse()
        finally:
            release.set()
        await task
        restored = OrchestratorProgress()
        state = manager.load(restored, 2)
        assert restored.step == 3
        assert state == source().state_dict()

    asyncio.run(scenario())


def test_authored_small_model_recovery_example_prepares(recovery_inputs, tmp_path):
    docs, declaration = recovery_inputs
    example = Path(__file__).parents[2] / "configs/recovery/native-small-model"
    bindings = json.loads((example / "bindings.example.json").read_text())
    bindings["POLICY_MODEL"] = docs["trainer"]["model"]["name"]
    for key in bindings:
        if key.endswith("_SHA256"):
            bindings[key] = "a" * 64
    path = tmp_path / "paths.json"
    write_json(path, bindings)
    value = json.loads(declaration.read_text())
    value["environments"]["transport-test"] = value["environments"].pop("toy")
    write_json(declaration, value)
    directory = tmp_path / "example"
    report = prepare(
        **{name: example / (name + ".toml") for name in ("trainer", "orchestrator", "inference", "deployment")},
        bindings=path,
        output=directory,
        pin_parent=True,
        recovery=declaration,
    )
    assert report["plan"]["max_steps"] == 8 and report["plan"]["recovery"]["resume_step"] is None
    assert prepare_run(directory)["configured"]["recovery"]["restore"] is None


def cpu_process(directory, stage):
    result = subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--offline",
            "--python",
            sys.executable,
            "python",
            "-B",
            "-m",
            "tests.unit.checkpoint_recovery_cpu",
            str(directory),
            stage,
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads((directory / (stage + "-process.json")).read_text())["pid"]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def managed_recovery_worker(directory, task):
    hostname = f"127.0.0.{task + 1}"
    os.environ.update(
        SLURM_PROCID=str(task),
        SLURM_NODEID=str(task),
        SLURM_LOCALID="0",
        SLURM_NTASKS="2",
        SLURM_STEP_NUM_NODES="2",
        SLURM_JOB_ID="123",
        SLURM_STEP_ID="4",
        SLURMD_NODENAME=hostname,
        PRIME_RL_TRAINER_RDZV_PORT="29531",
    )
    socket.gethostname = lambda: hostname
    result = components.run_components(directory, 35)
    write_json(directory / f"cpu-task-{task}.json", result)


def test_real_failed_prepared_supervisors_produce_sealable_lifecycle(recovery_inputs, tmp_path, monkeypatch):
    docs, declaration = recovery_inputs
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    docs["inference"]["server"] = {"port": port}
    docs["orchestrator"]["model"]["client"]["base_url"] = [f"http://127.0.0.1:{port}/v1"]
    paths = write_inputs(docs, tmp_path)
    directory = tmp_path / "managed"
    prepare(**paths, output=directory, pin_parent=True, recovery=declaration)
    script = Path(__file__).with_name("checkpoint_recovery_services_cpu.py")

    def cpu_commands(directory, plan, task, python, endpoint, observation_id):
        if task == 0:
            return {
                "trainer": [
                    python,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=1",
                    str(script),
                    str(directory),
                    "trainer",
                ]
            }
        return {name: [python, str(script), str(directory), name] for name in ("inference", "orchestrator")}

    resolve = socket.getaddrinfo
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, *args, **kwargs: resolve("127.0.0.1" if host == "cpu-trainer" else host, *args, **kwargs),
    )
    monkeypatch.setattr(components, "observe_devices", lambda environment, plan: (False, [0]))
    monkeypatch.setattr(components, "commands", cpu_commands)
    workers = [
        multiprocessing.get_context("fork").Process(target=managed_recovery_worker, args=(directory, task))
        for task in range(2)
    ]
    try:
        for worker in workers:
            worker.start()
        deadline = time.monotonic() + 45
        for worker in workers:
            worker.join(max(0, deadline - time.monotonic()))
            assert not worker.is_alive() and worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
    report = json.loads((directory / "run-completion.json").read_text())
    assert report["status"] == "failed" and report["launch"] and report["bootstrap"]
    sealed = recovery.seal(directory, 2, tmp_path / "managed-seal.json")
    trainer = sealed["restore"]["trainer"]["receipt"]
    lifecycle = json.loads((directory / "component-execution/tasks/0/lifecycle.json").read_text())
    assert str(trainer["pid"]) in lifecycle["components"]["trainer"]["owned_processes"]
    assert lifecycle["components"]["trainer"]["owned_processes_stopped"] is True
    assert lifecycle["components"]["trainer"]["cleanup_error"] is None
    assert trainer["host"] == "127.0.0.1"


def stopped_attempt(docs, declaration, tmp_path, monkeypatch):
    paths = write_inputs(docs, tmp_path)
    directory = tmp_path / "prepared"
    prepare(**paths, output=directory, pin_parent=True, recovery=declaration)
    report = prepare_run(directory)
    report["observation_id"] = str(uuid.uuid4())
    write_json(directory / "run-completion.json", report)
    pid = cpu_process(directory, "save")
    plan = report["plan"]
    document = report["configured"]["recovery"]
    role = {"document": document, "sha256": recovery.digest(document), "role": "orchestrator"}
    with monkeypatch.context() as patch:
        patch.setenv(observation.ENV, report["observation_directory"])
        patch.setenv(observation.ID_ENV, report["observation_id"])
        patch.setattr(socket, "gethostname", lambda: "cpu-policy")
        from prime_rl.configs.orchestrator import CheckpointConfig

        manager = OrchestratorCheckpoint(directory / "run/run_default", CheckpointConfig(resume_step=None))
        progress = OrchestratorProgress(step=3, total_tokens=10, total_samples=2)
        snapshot = replace(progress)
        progress.step = 20
        manager.save(snapshot, 2, source().state_dict(), recovery=role, env_info={"toy": {"num_tasks": 13}})
        before = observation.file_identity(manager.get_ckpt_path(2) / "progress.pt")
        with pytest.raises(FileExistsError):
            manager.save(progress, 2, source().state_dict(), recovery=role, env_info={"toy": {"num_tasks": 13}})
        assert observation.file_identity(manager.get_ckpt_path(2) / "progress.pt") == before
    binding = input_binding(report)
    step = dict(nodes=2, job_id=123, step_id=4, restart_count=0, rdzv_port=29531)
    bootstrap = dict(
        binding=binding,
        observation_id=report["observation_id"],
        step=step,
        source=report["source"],
        parent=report["parent"],
    )
    launch = dict(
        binding=binding, observation_id=report["observation_id"], step=step, rdzv_endpoint="cpu-trainer:29531", tasks=[]
    )
    control = directory / "component-execution"
    write_json(control / "bootstrap.json", bootstrap)
    report["bootstrap"] = observation.file_identity(control / "bootstrap.json")
    for task, host in enumerate(("cpu-trainer", "cpu-policy")):
        root = control / "tasks" / str(task)
        preflight = dict(
            binding=binding,
            observation_id=report["observation_id"],
            scheduler={**step, "task": task, "hostname": host},
            role=plan["tasks"][task]["role"],
            assigned_devices=[0],
            selected_devices=selected_devices(plan, task, [0]),
            source=report["source"],
            parent=report["parent"],
            runtime=report["runtime"],
        )
        write_json(root / "preflight.json", preflight)
        task_commands = commands(
            directory, plan, task, sys.executable, launch["rdzv_endpoint"], report["observation_id"]
        )
        launch["tasks"].append(
            dict(
                task=task,
                hostname=host,
                preflight=observation.file_identity(root / "preflight.json"),
                commands=task_commands,
            )
        )
        lifecycle = dict(
            task=task,
            observation_id=report["observation_id"],
            binding=binding,
            preflight=observation.file_identity(root / "preflight.json"),
            components={
                name: dict(
                    owned_processes_stopped=True,
                    cleanup_error=None,
                    command=command,
                    owned_processes={str(pid if name == "trainer" else os.getpid()): "CPU scheduler fixture"},
                )
                for name, command in task_commands.items()
            },
        )
        write_json(root / "lifecycle.json", lifecycle)
    write_json(control / "launch.json", launch)
    report["launch"] = observation.file_identity(control / "launch.json")
    write_json(directory / "run-completion.json", report)
    return directory, paths


def equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        return torch.equal(actual, expected)
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(equal(actual[key], value) for key, value in expected.items())
    if isinstance(expected, (tuple, list)):
        return (
            type(actual) is type(expected)
            and len(actual) == len(expected)
            and all(equal(a, b) for a, b in zip(actual, expected))
        )
    return actual == expected


def test_stopped_seal_fresh_prepare_and_separate_process_dcp_restore(recovery_inputs, tmp_path, monkeypatch):
    docs, declaration = recovery_inputs
    directory, paths = stopped_attempt(docs, declaration, tmp_path, monkeypatch)
    sealed_path = tmp_path / "sealed.json"
    sealed = recovery.seal(directory, 2, sealed_path)
    assert sealed["restore"]["trainer"]["receipt"]["payload"]["evidence"]["progress"]["total_tokens"] == 12
    assert sealed["restore"]["orchestrator"]["receipt"]["payload"]["progress"]["step"] == 3
    restored_dir = tmp_path / "restored"
    prepare(**paths, output=restored_dir, pin_parent=True, recovery=sealed_path)
    report = prepare_run(restored_dir)
    assert report["plan"]["recovery"]["resume_step"] == 2 and recovery.first_step(report["configured"]) == 3
    report["observation_id"] = str(uuid.uuid4())
    write_json(restored_dir / "run-completion.json", report)
    restored_pid = cpu_process(restored_dir, "restore")
    assert restored_pid != json.loads((directory / "save-process.json").read_text())["pid"]
    assert equal(
        torch.load(restored_dir / "restored-state.pt", weights_only=False),
        torch.load(directory / "control-state.pt", weights_only=False),
    )
    from prime_rl.configs.orchestrator import CheckpointConfig

    manager = OrchestratorCheckpoint(restored_dir / "run/run_default", CheckpointConfig(resume_step=None))
    progress = OrchestratorProgress()
    state = manager.load_from_path(progress, Path(sealed["restore"]["orchestrator"]["artifact"]["pin"]["path"]))
    with monkeypatch.context() as patch:
        patch.setenv(observation.ENV, str(restored_dir / "observations"))
        patch.setenv(observation.ID_ENV, report["observation_id"])
        recovery.orchestrator_restored(
            {"document": sealed, "sha256": recovery.digest(sealed)}, source(), state, progress
        )
        observation.emit("batch_sent", step=3)
    rows = observation.read_journals(restored_dir / "observations")
    restored_trainer = next(row for row in rows if row["event"] == "trainer_recovery_restored")
    rows.append(
        {
            **{key: restored_trainer[key] for key in ("host", "pid")},
            "sequence": restored_trainer["sequence"] + 0.5,
            "event": "trainer_transfer",
            "payload": {"step": 2, "transfer": {"descriptor": {"step": 2, "optimizer_steps_completed": 0}}},
        }
    )
    assert recovery.join_recovery(rows, report["configured"])["mode"] == "restored"
    for step in (0, 7, 8):
        with pytest.raises(ValueError):
            recovery.seal(directory, step, tmp_path / f"bad-{step}.json")
    with pytest.raises(FileExistsError):
        prepare(**paths, output=restored_dir, pin_parent=True, recovery=sealed_path)
    for name, contents in (("rng/rank_0.pt", b"changed"), (".metadata", b"changed")):
        path = directory / "run/checkpoints/step_2/trainer" / name
        before = path.read_bytes()
        path.write_bytes(contents)
        with pytest.raises((ValueError, FileNotFoundError)):
            recovery.verify_document(sealed)
        path.write_bytes(before)
    lifecycle = directory / "component-execution/tasks/0/lifecycle.json"
    before = lifecycle.read_bytes()
    broken = json.loads(before)
    broken["components"]["trainer"]["owned_processes_stopped"] = False
    write_json(lifecycle, broken)
    with pytest.raises(ValueError, match="stopped"):
        recovery.seal(directory, 2, tmp_path / "live.json")
    lifecycle.write_bytes(before)
    lifecycle.rename(lifecycle.with_suffix(".missing"))
    with pytest.raises(FileNotFoundError):
        recovery.seal(directory, 2, tmp_path / "missing-lifecycle.json")
    lifecycle.with_suffix(".missing").rename(lifecycle)
    trainer_path = directory / "run/checkpoints/step_2/trainer"
    shard = next(trainer_path.glob("*.distcp"))
    before = shard.read_bytes()
    shard.write_bytes(before[:100])
    with pytest.raises(ValueError, match="storage"):
        recovery.dcp_complete(trainer_path)
    with pytest.raises(ValueError):
        recovery.verify_document(sealed)
    shard.write_bytes(before)
    changed_manifest = copy.deepcopy(sealed)
    changed_manifest["restore"]["trainer"]["receipt"]["payload"]["step"] = 4
    with pytest.raises(ValueError, match="receipt"):
        recovery.verify_document(changed_manifest)
    for remaining in (1, 2):
        too_short = copy.deepcopy(docs)
        for role in ("trainer", "orchestrator"):
            too_short[role]["max_steps"] = 2 + remaining
        with pytest.raises(ValueError, match="remaining"):
            resolve_plan(too_short, tmp_path / "short/run", recovery=sealed)
    changed = copy.deepcopy(docs)
    changed["trainer"]["optim"] = {"lr": 0.02}
    with pytest.raises(ValueError, match="science"):
        resolve_plan(changed, tmp_path / "different/run", recovery=sealed)
    parent_config = Path(docs["trainer"]["model"]["name"]) / "config.json"
    parent_config.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="parent bytes"):
        recovery.verify_document(sealed)
