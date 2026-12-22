"""Fixed-roster recovery contracts. GPU/provider roles are explicit CPU fixtures."""

import asyncio
import copy
import json
import multiprocessing
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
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
        docs["deployment"]["gpus_per_node"] = 2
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
    hostname = "cpu-judge" if task == 2 else f"127.0.0.{task + 1}"
    nodes = json.loads((directory / "handoff.json").read_text())["plan"]["nodes"]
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
        OMP_NUM_THREADS="1",
    )
    socket.gethostname = lambda: hostname
    result = components.run_components(directory, 75)
    write_json(directory / f"cpu-task-{task}.json", result)


@pytest.mark.parametrize("trainer_ranks", [1, 4])
def test_real_failed_prepared_supervisors_produce_sealable_lifecycle(
    recovery_inputs,
    tmp_path,
    monkeypatch,
    trainer_ranks,
    judge_tp=1,
    checkpoint_interval=2,
    run_attempt_override=None,
    colocated=False,
    planned_stop=False,
):
    docs, declaration = recovery_inputs
    for role in ("trainer", "orchestrator"):
        docs[role]["ckpt"]["interval"] = checkpoint_interval
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    docs["inference"]["server"] = {"port": port}
    docs["orchestrator"]["model"]["client"]["base_url"] = [f"http://127.0.0.1:{port}/v1"]
    if trainer_ranks == 4:
        docs["deployment"].update(gpus_per_node=4, num_infer_replicas=2, policy_replicas_per_node=2)
        docs["orchestrator"]["num_train_workers"] = 4
        docs["orchestrator"]["model"]["client"].update(
            request_drain_replicas=2, base_url=[f"http://127.0.0.1:{port + index}/v1" for index in range(2)]
        )
        for role in ("trainer", "orchestrator"):
            docs[role]["weight_broadcast"]["inference_world_size"] = 2
        judge = tmp_path / "judge"
        judge.mkdir()
        (judge / "config.json").write_text("{}")
        (judge / "model.safetensors").write_bytes(b"CPU frozen judge inventory fixture")
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            judge_port = listener.getsockname()[1]
        docs["judge"] = {
            "api_server_count": 1,
            "model": {"name": str(judge), "max_model_len": 128, "dtype": "bfloat16"},
            "parallel": {"tp": judge_tp, "dp": 1},
            **({"max_num_seqs": 16} if judge_tp == 2 else {}),
            "server": {"port": judge_port},
        }
        docs["orchestrator"]["train"]["env"].append(
            {
                "id": "rubric-judge-env",
                "name": "judge-think",
                "args": {
                    "custom_rm": True,
                    "judge_model_path": str(judge),
                    "rm_server_url": f"http://cpu-judge:{judge_port}",
                },
            }
        )
        inputs = json.loads(declaration.read_text())
        inputs["environments"]["judge-think"] = copy.deepcopy(inputs["environments"]["toy"])
        write_json(declaration, inputs)
    if colocated:
        docs["deployment"] = dict(
            type="single_node", gpus_per_node=8, num_train_gpus=4, num_infer_gpus=2, num_rm_gpus=judge_tp
        )
        docs["judge"]["data_parallel_rpc_port"] = 13347
        docs["orchestrator"]["train"]["env"][-1]["args"]["rm_server_url"] = f"http://127.0.0.1:{judge_port}"
    paths = write_inputs(docs, tmp_path)
    directory = tmp_path / "managed"
    prepare(**paths, output=directory, pin_parent=True, recovery=declaration)
    from tests.unit.checkpoint_recovery_services_cpu import cpu_commands

    resolve = socket.getaddrinfo
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, *args, **kwargs: resolve(
            {"cpu-trainer": "127.0.0.1", "cpu-judge": "127.0.0.3"}.get(host, host), *args, **kwargs
        ),
    )
    monkeypatch.setattr(
        components, "observe_devices", lambda environment, plan: (False, list(range(plan["gpus_per_node"])))
    )
    monkeypatch.setattr(components, "commands", cpu_commands)
    if planned_stop:
        monkeypatch.setenv("PRIME_CPU_CLEANUP_CASE", "colocated")

    def run_attempt(path):
        if run_attempt_override is not None:
            return run_attempt_override(path)
        workers = [
            multiprocessing.get_context("fork").Process(target=managed_recovery_worker, args=(path, task))
            for task in range(json.loads((path / "handoff.json").read_text())["plan"]["nodes"])
        ]
        try:
            for worker in workers:
                worker.start()
            deadline = time.monotonic() + 85
            if planned_stop and path == directory:
                while True:
                    assert time.monotonic() < deadline, "Checkpoint commitments did not arrive before planned stop"
                    if (path / "observations").is_dir():
                        rows = observation.read_journals(path / "observations", allow_incomplete=True)
                        committed = [
                            row
                            for row in rows
                            if row["event"].endswith("_recovery_checkpoint_saved")
                            and row["payload"]["step"] == checkpoint_interval
                        ]
                        if len(committed) == trainer_ranks + 1:
                            break
                    time.sleep(0.02)
                owner = json.loads((path / "component-execution/coordinator-owner.json").read_text())
                assert len(workers) == 1 and owner["pid"] == workers[0].pid
                os.kill(workers[0].pid, signal.SIGTERM)
                while not (path / "component-execution/tasks/0/failure.json").exists():
                    assert time.monotonic() < deadline and workers[0].is_alive()
                    time.sleep(0.02)
                for _ in range(3):
                    assert workers[0].is_alive()
                    os.kill(workers[0].pid, signal.SIGTERM)
                    time.sleep(0.02)
            for worker in workers:
                worker.join(max(0, deadline - time.monotonic()))
                assert not worker.is_alive() and worker.exitcode == 0
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
                    worker.join(5)

    run_attempt(directory)
    report = json.loads((directory / "run-completion.json").read_text())
    assert report["status"] == "failed" and report["launch"] and report["bootstrap"]
    if planned_stop:
        assert "Worker received signal [15]" in report["failure"]
    if trainer_ranks == 4:
        assert report["plan"]["judge"]["gpus"] == judge_tp
        effective_judge = tomllib.loads((directory / "judge.effective.toml").read_text())
        assert effective_judge["parallel"]["tp"] == judge_tp
        if judge_tp == 2:
            assert effective_judge["max_num_seqs"] == 16
    sealed = recovery.seal(directory, checkpoint_interval, tmp_path / "managed-seal.json")
    trainer = sealed["restore"]["trainer"]["receipt"]
    lifecycle = json.loads((directory / "component-execution/tasks/0/lifecycle.json").read_text())
    assert str(trainer["pid"]) in lifecycle["components"]["trainer"]["owned_processes"]
    assert lifecycle["components"]["trainer"]["owned_processes_stopped"] is True
    assert lifecycle["components"]["trainer"]["cleanup_error"] is None
    assert trainer["host"] == "127.0.0.1"
    if trainer_ranks == 1:
        return
    retained = sealed["restore"]
    if colocated:
        assert retained["topology"]["layout"] == "single_node"
        assert retained["topology"]["trainer_world_size"] == 4 and retained["topology"]["gpus_per_node"] == 8
        assert set(lifecycle["components"]) == {"trainer", "orchestrator", "inference-0", "inference-1", "judge"}
        changed = copy.deepcopy(sealed)
        changed["restore"]["topology"]["tasks"][0]["component_devices"]["judge"] = [0, 1]
        with pytest.raises(ValueError, match="topology"):
            resolve_plan(docs, tmp_path / "wrong-topology/run", recovery=changed)
        missing = copy.deepcopy(sealed)
        missing["restore"].pop("topology")
        with pytest.raises(ValueError, match="topology"):
            recovery.validate_document(missing)
    ranks = recovery.trainer_receipts(retained)
    assert [row["payload"]["rank"] for row in ranks] == list(range(4))
    assert len({row["payload"]["rng_state_sha256"] for row in ranks}) == 4
    assert [row["payload"]["evidence"]["progress"]["total_tokens"] for row in ranks] == [
        checkpoint_interval * (6 + rank) for rank in range(4)
    ]
    assert [row["payload"]["evidence"]["progress"]["total_samples"] for row in ranks] == [
        checkpoint_interval * (2 + rank) for rank in range(4)
    ]
    assert retained["judge_parent"]["inventory"]["directory"] == str(judge)
    placed = copy.deepcopy(docs)
    placed["judge"]["server"]["port"] += 1
    judge_host = "127.0.0.1" if colocated else "new-judge"
    placed["orchestrator"]["train"]["env"][-1]["args"]["rm_server_url"] = f"http://{judge_host}:{judge_port + 1}"
    assert (
        resolve_plan(placed, tmp_path / "relocated/run", recovery=sealed)[2]["recovery"]["resume_step"]
        == checkpoint_interval
    )
    for fault in ("world", "judge", "judge_tp", "judge_concurrency", "reward", "horizon"):
        changed = copy.deepcopy(docs)
        if fault == "world":
            changed["deployment"]["gpus_per_node"] = changed["orchestrator"]["num_train_workers"] = 2
        elif fault == "judge":
            changed["judge"]["model"]["dtype"] = "float32"
        elif fault == "judge_tp":
            changed["judge"]["parallel"]["tp"] = 1 if judge_tp == 2 else 2
        elif fault == "judge_concurrency":
            changed["judge"]["max_num_seqs"] = 17
        elif fault == "reward":
            changed["orchestrator"]["train"]["env"][-1]["args"]["language_reward_weight"] = 0.9
        else:
            changed["trainer"]["max_steps"] = changed["orchestrator"]["max_steps"] = 9
        with pytest.raises(ValueError):
            resolve_plan(changed, tmp_path / "changed/run", recovery=sealed)
    for row in ranks:
        assert str(row["pid"]) in lifecycle["components"]["trainer"]["owned_processes"]
    restored = tmp_path / "managed-restored"
    prepare(**paths, output=restored, pin_parent=True, recovery=tmp_path / "managed-seal.json")
    run_attempt(restored)
    resumed_report = json.loads((restored / "run-completion.json").read_text())
    assert resumed_report["status"] == "failed"
    for rank in range(4):
        control = torch.load(directory / f"control-state-rank-{rank}.pt", weights_only=False)
        actual = torch.load(restored / f"restored-state-rank-{rank}.pt", weights_only=False)
        assert equal(actual, control)
    for service in ("inference-0", "inference-1", "judge"):
        first = json.loads((directory / f"cpu-service-{service}.json").read_text())
        second = json.loads((restored / f"cpu-service-{service}.json").read_text())
        assert first["pid"] != second["pid"] and first["engine"] != second["engine"]
    rows = observation.read_journals(restored / "observations")
    restored_rank_zero = next(
        row for row in rows if row["event"] == "trainer_recovery_restored" and row["payload"]["rank"] == 0
    )
    # Transfer arithmetic only; the real sender/two-worker wire is exercised in
    # test_nccl_native_lifecycle with the same restored step/count semantics.
    rows.append(
        {
            **{key: restored_rank_zero[key] for key in ("host", "pid")},
            "sequence": restored_rank_zero["sequence"] + 0.5,
            "event": "trainer_transfer",
            "payload": {
                "step": checkpoint_interval,
                "transfer": {"descriptor": {"step": checkpoint_interval, "optimizer_steps_completed": 0}},
            },
        }
    )
    assert recovery.join_recovery(rows, resumed_report["configured"])["mode"] == "restored"
    for rank in range(4):
        missing = [
            row for row in rows if not (row["event"] == "trainer_recovery_restored" and row["payload"]["rank"] == rank)
        ]
        with pytest.raises(ValueError, match="restore receipt"):
            recovery.join_recovery(missing, resumed_report["configured"])
    duplicated = copy.deepcopy(sealed)
    duplicated["restore"]["trainer"]["rank_receipts"][1] = ranks[0]
    with pytest.raises(ValueError, match="rank roster"):
        recovery.validate_document(duplicated)
    for name in ("rng/rank_3.pt", "__3_0.distcp"):
        path = directory / f"run/checkpoints/step_{checkpoint_interval}/trainer" / name
        before = path.read_bytes()
        path.write_bytes(b"corrupt")
        with pytest.raises(ValueError):
            recovery.verify_document(sealed)
        path.write_bytes(before)
    path = judge / "model.safetensors"
    before = path.read_bytes()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        recovery.verify_document(sealed)
    path.write_bytes(before)
    missing = copy.deepcopy(sealed)
    missing["restore"]["trainer"]["rank_receipts"].pop()
    with pytest.raises(ValueError):
        recovery.validate_document(missing)


def test_real_four_rank_recovery_with_pinned_tp2_judge_and_step_three(recovery_inputs, tmp_path, monkeypatch):
    """Actual CPU trainer state; TP2 judge remains a readiness-only CPU service."""
    test_real_failed_prepared_supervisors_produce_sealable_lifecycle(
        recovery_inputs, tmp_path, monkeypatch, trainer_ranks=4, judge_tp=2, checkpoint_interval=3
    )


@pytest.mark.parametrize("planned_stop", [False, True])
def test_real_single_node_four_rank_recovery_with_two_policies_and_tp2_judge(
    recovery_inputs, tmp_path, monkeypatch, planned_stop
):
    """One actual CPU supervisor; real sharded trainer state and synthetic services."""
    test_real_failed_prepared_supervisors_produce_sealable_lifecycle(
        recovery_inputs,
        tmp_path,
        monkeypatch,
        trainer_ranks=4,
        judge_tp=2,
        checkpoint_interval=3,
        colocated=True,
        planned_stop=planned_stop,
    )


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
