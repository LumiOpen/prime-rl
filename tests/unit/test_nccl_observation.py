"""Native NCCL metadata/barrier tests without entering a collective."""

import copy
import uuid
from pathlib import Path

import pytest

from prime_rl.utils import nccl_observation as nccl
from prime_rl.utils.rl_observation import ID_ENV


@pytest.fixture
def transfer(tmp_path, monkeypatch):
    monkeypatch.setenv(ID_ENV, str(uuid.uuid4()))
    return nccl.create_transfer(
        tmp_path / "run" / "broadcasts" / "step_0",
        step=0,
        optimizer_steps_completed=0,
        receiver_count=2,
        frame_count=1,
        schema={"weight": {"shape": [2, 3], "dtype": "BF16"}},
    )


def ready_record(transfer, rank):
    descriptor = transfer["descriptor"]
    return {
        "observation_id": descriptor["observation_id"],
        "transfer_id": descriptor["transfer_id"],
        "descriptor_sha256": transfer["descriptor_sha256"],
        "engine_id": str(uuid.uuid4()),
        "expected_generation": 0,
        "reload_id": str(uuid.uuid4()),
        "nccl_rank": rank,
        "host": "cpu-fixture",
        "pid": 100 + rank,
    }


def test_complete_roster_go_binds_each_receiver_without_collective(transfer):
    directory = Path(transfer["directory"])
    ready = [ready_record(transfer, rank) for rank in (1, 2)]
    for row in ready:
        nccl.write_record(directory / f"ready-{row['nccl_rank']}.json", row)
    assert nccl.sender_go(transfer, 1) == ready
    for row in ready:
        nccl.receiver_wait_go(transfer, row, 1)
    assert not (directory / "abort.json").exists()
    with pytest.raises(FileExistsError):
        nccl.write_record(directory / "go.json", {})


@pytest.mark.parametrize(
    "fault", ["reject", "missing", "foreign_launch", "foreign_rank", "shared_engine", "shared_pid", "generation"]
)
def test_bad_or_missing_receiver_aborts_before_collective(transfer, fault):
    directory = Path(transfer["directory"])
    first, second = ready_record(transfer, 1), ready_record(transfer, 2)
    if fault == "foreign_launch":
        second["observation_id"] = str(uuid.uuid4())
    elif fault == "foreign_rank":
        second["nccl_rank"] = 3
    elif fault == "shared_engine":
        second["engine_id"] = first["engine_id"]
    elif fault == "shared_pid":
        second["pid"] = first["pid"]
    elif fault == "generation":
        second["expected_generation"] = 1
    nccl.write_record(directory / "ready-1.json", first)
    if fault == "reject":
        nccl.write_record(directory / "reject-2.json", {"reason": "schema"})
    elif fault != "missing":
        nccl.write_record(directory / "ready-2.json", second)
    with pytest.raises((ValueError, TimeoutError)):
        nccl.sender_go(transfer, 0.01)
    assert (directory / "abort.json").exists() and not (directory / "go.json").exists()
    with pytest.raises(ValueError, match="aborted"):
        nccl.receiver_wait_go(transfer, first, 0.01)


def test_descriptor_requires_its_launch_and_request_identity(transfer, monkeypatch):
    request = nccl.NCCLReloadRequest(
        reload_id=str(uuid.uuid4()),
        transfer_dir=transfer["directory"],
        transfer_id=transfer["descriptor"]["transfer_id"],
        descriptor_sha256=transfer["descriptor_sha256"],
        step=0,
        expected_generation=0,
    )
    assert (
        nccl.load_transfer(transfer["directory"], request, observation_id=transfer["descriptor"]["observation_id"])
        == transfer
    )
    monkeypatch.setenv(ID_ENV, str(uuid.uuid4()))
    with pytest.raises(ValueError, match="launch"):
        nccl.load_transfer(transfer["directory"], request, observation_id=str(uuid.uuid4()))


def test_go_record_cannot_bind_a_different_ready_roster(transfer):
    directory = Path(transfer["directory"])
    rows = [ready_record(transfer, rank) for rank in (1, 2)]
    for row in rows:
        nccl.write_record(directory / f"ready-{row['nccl_rank']}.json", row)
    nccl.sender_go(transfer, 1)
    changed = copy.deepcopy(rows[0])
    changed["reload_id"] = str(uuid.uuid4())
    with pytest.raises(ValueError, match="complete roster"):
        nccl.receiver_wait_go(transfer, changed, 1)


def test_missing_go_times_out_without_entering_collective(transfer):
    with pytest.raises(TimeoutError, match="before collective entry"):
        nccl.receiver_wait_go(transfer, ready_record(transfer, 1), 0.01)


@pytest.mark.parametrize("fault", [None, "digest", "missing", "duplicate", "foreign_engine", "optimizer_count"])
def test_completed_stream_requires_exact_owned_roster_and_startup_is_not_trained(transfer, fault):
    directory = Path(transfer["directory"])
    ready = [ready_record(transfer, rank) for rank in (1, 2)]
    rows = []
    for item in ready:
        nccl.write_record(directory / f"ready-{item['nccl_rank']}.json", item)
        rows.append(
            {
                "event": "request_consistency_transport_initialized",
                "payload": {
                    "binding": {
                        "engine_id": item["engine_id"],
                        "nccl_rank": item["nccl_rank"],
                        "complete": True,
                        "inference_world_size": 2,
                        "host": item["host"],
                        "pid": item["pid"],
                    }
                },
            }
        )
    nccl.sender_go(transfer, 1)
    stream = {
        "stream_sha256": "a" * 64,
        "schema_sha256": transfer["descriptor"]["schema_sha256"],
        "frames": 1,
        "tensors": 1,
        "bytes": 12,
    }
    completion, receipt = nccl.sender_completed(transfer, stream, ready, 0.1)
    trainer = {
        "event": "trainer_transfer",
        "receipt": "trainer",
        "sequence": 1,
        **transfer["descriptor"]["sender"],
        "payload": {
            "transfer": transfer,
            "completion": completion,
            "sender_receipt": receipt,
            "step": 0,
            "run_directory": transfer["descriptor"]["run_directory"],
        },
    }
    rows.append(trainer)
    for item in ready:
        source = nccl.receiver_completed(transfer, stream, item, 0.1)
        rows.append(
            {
                "event": "worker_load_completed",
                "receipt": item["reload_id"],
                "host": item["host"],
                "pid": item["pid"],
                "payload": {
                    "weight_source": source,
                    "nccl_rank": item["nccl_rank"],
                    "engine_id": item["engine_id"],
                    "nonce": item["reload_id"],
                    "generation": 1,
                    "stream": stream,
                    "sampled_change": "observed",
                },
            }
        )
    if fault == "digest":
        rows[-1]["payload"]["weight_source"]["stream_sha256"] = "b" * 64
    elif fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows.append(copy.deepcopy(rows[-1]))
    elif fault == "foreign_engine":
        rows[-1]["payload"]["engine_id"] = str(uuid.uuid4())
    elif fault == "optimizer_count":
        rows.append({"event": "prepared_trainer_optimizer_step", "sequence": 0, **transfer["descriptor"]["sender"]})
    for row in rows:
        row["observation_id"] = transfer["descriptor"]["observation_id"]
    if fault:
        with pytest.raises(ValueError):
            nccl.verify_transfers(rows)
    else:
        assert nccl.verify_transfers(rows) == {transfer["descriptor"]["transfer_id"]: trainer}
        assert not nccl.optimizer_transfer(trainer)
        trained = copy.deepcopy(trainer)
        trained["payload"]["transfer"]["descriptor"].update(update_kind="optimizer_update", optimizer_steps_completed=1)
        assert nccl.optimizer_transfer(trained)
        with pytest.raises(ValueError, match="checkpoint identity"):
            nccl.weight_source({"weight_source": rows[-1]["payload"]["weight_source"], "checkpoint_sha256": "a" * 64})
        with pytest.raises(ValueError, match="completed sender transfer"):
            nccl.receiver_completed(transfer, {**stream, "stream_sha256": "b" * 64}, ready[0], 0.1)


def test_sender_completion_is_bounded_and_exclusive(transfer):
    with pytest.raises(TimeoutError, match="entire transfer group"):
        nccl.receiver_completed(transfer, {}, ready_record(transfer, 1), 0.01)


@pytest.mark.asyncio
async def test_pool_waits_for_durable_sender_descriptor_before_resolving_transfer(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from prime_rl.utils.client import StaticInferencePool

    identity = str(uuid.uuid4())
    monkeypatch.setenv(ID_ENV, identity)
    directory = tmp_path / "run" / "broadcasts" / "step_0"
    pool = object.__new__(StaticInferencePool)
    pool._transport = nccl.TransportContract("nccl", "trainer", 29501, 1, 2)
    calls = []

    async def reload(path, step, *, source):
        assert (directory / "STABLE").is_file()
        assert source == nccl.load_transfer(source["directory"], observation_id=identity)
        calls.append((path, step, source))

    pool._consistency = [SimpleNamespace(reload=reload)]
    operation = asyncio.create_task(pool.update_weights(directory, step=0))
    await asyncio.sleep(0.05)
    assert not operation.done() and not directory.exists()
    transfer = nccl.create_transfer(
        directory,
        step=0,
        optimizer_steps_completed=0,
        receiver_count=1,
        frame_count=1,
        schema={"weight": {"shape": [1], "dtype": "BF16"}},
    )
    await asyncio.sleep(0.05)
    assert not operation.done() and not calls
    (directory / "STABLE").touch()
    await asyncio.wait_for(operation, timeout=2)
    assert calls == [(directory, 0, transfer)]
    with pytest.raises(TimeoutError, match="publish STABLE"):
        await asyncio.to_thread(
            nccl.wait_transfer_for_step, directory / "missing", observation_id=identity, timeout=0.01
        )


@pytest.mark.asyncio
async def test_client_reconciles_nccl_initialization_and_reload_without_replay(transfer):
    import json

    import httpx

    from prime_rl.utils.request_consistency import RequestConsistency
    from prime_rl.utils.request_consistency_client import RequestConsistencyClient

    engine = str(uuid.uuid4())

    class Port:
        async def initialize_transport(self, request):
            return {
                "engine_id": engine,
                "nccl_rank": 1,
                "rendezvous_host": request["host"],
                "rendezvous_port": request["port"],
                "inference_world_size": request["inference_world_size"],
            }

        async def fence(self):
            pass

        async def load(self, request):
            assert isinstance(request, nccl.NCCLReloadRequest)
            return request.expected_generation + 1

        async def reset_cache(self):
            return True

        async def resume(self):
            pass

    gate = RequestConsistency(Port(), 1, transport="nccl")
    posts = []

    async def handle(request):
        if request.method == "POST":
            posts.append(request.url.path)
            data = json.loads(request.content)
            assert data.pop("engine_id") == engine
            if request.url.path.endswith("init_broadcaster"):
                await gate.initialize_transport(data)
            else:
                await gate.reload(nccl.NCCLReloadRequest(**data))
            raise httpx.ReadError("completed response lost", request=request)
        state = gate.status(request.url.params.get("reload_id"))
        return httpx.Response(200, json={**state, "engine_id": engine})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url="http://policy") as client:
        protocol = RequestConsistencyClient(client, transport=nccl.TransportContract("nccl", "trainer", 29501, 2, 1))
        await protocol.initialize()
        await protocol.initialize_transport()
        await protocol.reload(Path(transfer["directory"]).parents[1], 0, source=transfer)
        assert protocol.generation == 1
        assert posts == ["/consistent/init_broadcaster", "/consistent/reload"]
        with pytest.raises(RuntimeError, match="fresh owned"):
            await protocol.initialize_transport()


def test_owned_cpu_reload_joins_actual_native_wire_and_sender_completion(tmp_path, monkeypatch):
    import ast
    import socket
    import time
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import asdict
    from types import SimpleNamespace

    import torch
    from safetensors.torch import save_file

    from prime_rl.inference.request_consistency import bind_worker, reload_worker, validate_worker_states
    from prime_rl.utils import rl_observation as obs
    from prime_rl.utils import run_prepared as prepared
    from prime_rl.utils.nccl_transfer import NCCLStreamDigest, broadcast_state_dict, receive_state_dict
    from tests.unit.inference.test_request_consistency_integration import worker
    from tests.unit.test_nccl_transfer import CPUCollective
    from tests.unit.test_rl_observation import record_batch, record_request, sample

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(obs.ENV, str(tmp_path / "journals"))
    monkeypatch.setenv(obs.ID_ENV, str(uuid.uuid4()))
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")
    parent = tmp_path / "parent"
    parent.mkdir()
    save_file({"weight": torch.ones(2, 3, dtype=torch.bfloat16)}, parent / "model.safetensors")
    value = worker(parent)
    value.model_runner.model.bfloat16()
    value.model_runner.model_config.hf_config = SimpleNamespace(num_hidden_layers=0)
    value.weight_transport = "nccl"
    engine = str(uuid.uuid4())
    bound = bind_worker(value, engine)
    initial = obs.worker_state(value)
    initial_receipt = obs.emit(
        "request_consistency_initialized",
        engine_id=engine,
        weight_update_consistency="request_drain",
        workers=[bound],
        observed_workers=[initial],
    )
    obs.emit("prepared_trainer_started", rank=0, world_size=1, parent=str(parent))
    value._nccl_schema = nccl.parent_schema(parent)
    value._nccl_binding = {
        "engine_id": engine,
        "complete": True,
        "nccl_rank": 1,
        "inference_world_size": 1,
        "timeout": 1,
        "pid": initial["pid"],
        "host": socket.gethostname(),
    }
    obs.emit("request_consistency_transport_initialized", binding=value._nccl_binding)
    wire = deque()
    weights = {"weight": torch.full((2, 3), 2, dtype=torch.bfloat16)}

    class Receiver(CPUCollective):
        def broadcast(self, tensor, src):
            deadline = time.monotonic() + 2
            while not wire:
                assert time.monotonic() < deadline
                time.sleep(0.001)
            super().broadcast(tensor, src)

    def receive(hasher):
        state = dict(receive_state_dict(Receiver(wire, False), hasher))
        value.model_runner.model.load_state_dict(state)
        return hasher.finish()

    value._receive_transfer = receive

    sender_path = Path(__file__).parents[2] / "src/prime_rl/trainer/rl/broadcast/nccl.py"
    method = next(
        node
        for node in ast.walk(ast.parse(sender_path.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "_native_broadcast"
    )
    scope = {
        "time": time,
        "create_transfer": nccl.create_transfer,
        "sender_go": nccl.sender_go,
        "sender_completed": nccl.sender_completed,
        "NCCLStreamDigest": NCCLStreamDigest,
        "torch": SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda device: None)),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(sender_path), "exec"), scope)
    sender = SimpleNamespace(
        world=SimpleNamespace(is_master=True, world_size=1),
        native_schema=value._nccl_schema,
        config=SimpleNamespace(inference_world_size=1, timeout=2),
        multi_run_manager=SimpleNamespace(used_idxs=[7], ready_to_update={7: True}, idx_2_id={7: "test-run"}),
        nccl_broadcast_sender=SimpleNamespace(
            communicator=SimpleNamespace(device="cpu"),
            broadcast_weights=lambda model, step, hasher: broadcast_state_dict(
                weights, CPUCollective(wire, True), hasher
            ),
        ),
    )
    directory = tmp_path / "run" / "broadcasts" / "step_0"
    observation_id = obs.os.environ[obs.ID_ENV]
    with ThreadPoolExecutor(max_workers=1) as executor:
        complete = executor.submit(
            scope["_native_broadcast"],
            sender,
            SimpleNamespace(config=SimpleNamespace(num_hidden_layers=0)),
            0,
            [(7, directory)],
            0,
        )
        deadline = time.monotonic() + 2
        while not (directory / "STABLE").exists():
            assert time.monotonic() < deadline
            time.sleep(0.001)
        transfer = nccl.transfer_for_step(directory, observation_id=observation_id)
        request = nccl.NCCLReloadRequest(
            "reload1", transfer["directory"], transfer["descriptor"]["transfer_id"], transfer["descriptor_sha256"], 0, 0
        )
        loaded = reload_worker(value, asdict(request), engine)
        complete.result(timeout=2)
    assert validate_worker_states([loaded], generation=1, request=request, owner=engine) == 1
    assert not wire and torch.equal(value.model_runner.model.weight, weights["weight"])
    assert nccl.weight_source(loaded) == nccl.weight_source(obs.worker_state(value), observed=True)
    assert value._prime_physical_load == {"generation": 1, "complete": True}
    verified = nccl.verify_transfers(obs.read_journals(tmp_path / "journals"))
    assert not nccl.optimizer_transfer(verified[request.transfer_id])
    reloaded_receipt = obs.emit(
        "request_consistent_reload_completed",
        engine_id=engine,
        weight_update_consistency="request_drain",
        previous_reload_receipt=initial_receipt,
        generation=1,
        cache_reset=True,
        request=asdict(request),
        workers=[loaded],
        observed_workers=[obs.worker_state(value)],
    )
    sampled = sample()
    record_request(
        value,
        sampled,
        consistency={
            "weight_update_consistency": "request_drain",
            "consistency_generation": 1,
            "consistency_engine_id": engine,
        },
    )
    record_batch(1, [sampled])
    obs.emit("prepared_trainer_optimizer_step", rank=0, world_size=1, step=1)
    checkpoint_dir, export_dir = tmp_path / "checkpoint", tmp_path / "export"
    checkpoint_dir.mkdir()
    export_dir.mkdir()
    (checkpoint_dir / ".metadata").write_bytes(b"CPU collection fixture")
    (checkpoint_dir / "rank0.distcp").write_bytes(b"CPU collection fixture")
    save_file(weights, export_dir / "model.safetensors")
    (export_dir / "config.json").write_text("{}")
    for event, path in (("checkpoint", checkpoint_dir), ("export", export_dir)):
        obs.emit("prepared_trainer_final_" + event, rank=0, world_size=1, step=1, path=str(path))
    close_id = str(uuid.uuid4())
    closed = obs.emit(
        "request_consistency_closed",
        engine_id=engine,
        close_id=close_id,
        generation=1,
        previous_reload_receipt=reloaded_receipt,
        weight_update_consistency="request_drain",
    )
    pid = obs.os.getpid()
    with monkeypatch.context() as acknowledgement:
        acknowledgement.setattr(obs.os, "getpid", lambda: pid + 1)
        obs.emit(
            "request_consistency_close_acknowledged",
            engine_id=engine,
            close_id=close_id,
            generation=1,
            closure_receipt=closed,
        )
    monkeypatch.delenv(obs.ID_ENV)
    result = obs.verify(tmp_path / "journals", transfer["descriptor"]["observation_id"])
    assert result["samples_from_observed_trainer_reload"] == 0
    assert result["joined_samples"][0]["sampled_parameter_change_observed"] is True
    assert result["joined_samples"][0]["trainer_transfer_steps"] == [0]
    handoff = tmp_path / "handoff.json"
    handoff.write_text('{"scope":"CPU collection fixture"}')
    report = {
        "prepared": {"directory": str(tmp_path), "files": {}, "handoff": prepared.pin(handoff)},
        "readback_config": None,
        "source": prepared.source_inventory(),
        "parent": prepared.inventory(parent),
        "observation_id": observation_id,
        "observation_directory": str(tmp_path / "journals"),
        "runtime": None,
        "configured": {
            "max_steps": 1,
            "trainer_ranks": [0],
            "parent_directory": str(parent),
            "checkpoint_path": str(checkpoint_dir),
            "export_path": str(export_dir),
            "native_bf16": None,
        },
    }
    lifecycle = {
        "outcome": "awaiting_independent_completion_checks",
        "native_exit_code": 0,
        "owned_processes_stopped": True,
        "cleanup_error": None,
        "final_drain_error": None,
    }
    prepared.collect_completion(report, lifecycle)
    assert len(report["transfer_receipts"]) == 1
    assert report["transfer_receipts"][0]["files"] == prepared.inventory(transfer["directory"])
