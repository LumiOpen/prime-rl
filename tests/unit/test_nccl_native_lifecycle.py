"""Real worker MRO and two process journals over CPU wire buffers.

CUDA, vLLM's collective/loader hooks and numerical provider installation are
declared CPU boundaries. This tests ownership and completion, not GPU arithmetic.
"""

import ast
import asyncio
import copy
import json
import multiprocessing
import os
import time
import uuid
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from safetensors.torch import load_file, save_file

from prime_rl.utils import nccl_observation as nccl
from prime_rl.utils import rl_observation as obs
from prime_rl.utils import run_prepared as prepared
from prime_rl.utils.native_bf16 import emit_native, native_request_completed, native_request_started
from prime_rl.utils.nccl_transfer import NCCLStreamDigest, broadcast_integer, broadcast_state_dict
from tests.unit.test_native_bf16 import completion_rows
from tests.unit.test_rl_observation import record_batch, sample


def cpu_policy(parent, root, index, options, template, wire, results, retained_step=0):
    """Import production worker classes with only unavailable hardware ports supplied."""
    import logging
    import sys
    from contextlib import nullcontext
    from types import ModuleType

    def module(name, **values):
        value = ModuleType(name)
        value.__path__ = []
        value.__dict__.update(values)
        sys.modules[name] = value
        return value

    for name in (
        "vllm",
        "vllm.distributed",
        "vllm.distributed.device_communicators",
        "vllm.model_executor",
    ):
        module(name)

    class Collective:
        device = torch.device("cpu")

        def __init__(self, group, device):
            assert group.rank == index + 1 and group.world_size == 3 and device.index == 0

        def broadcast(self, tensor, src):
            assert src == 0
            value = torch.from_numpy(wire.get(timeout=10))
            if tensor.dtype == torch.bfloat16:
                value = value.view(torch.bfloat16)
            assert value.shape == tensor.shape and value.dtype == tensor.dtype
            tensor.copy_(value)

    loader_calls = []
    module("vllm.config", set_current_vllm_config=lambda config: nullcontext())
    module("vllm.logger", init_logger=logging.getLogger)
    module("vllm.distributed.device_communicators.pynccl", PyNcclCommunicator=Collective)
    module("vllm.distributed.utils", StatelessProcessGroup=NS(create=lambda **kwargs: NS(**kwargs)))
    module("vllm.model_executor.model_loader", DefaultModelLoader=object, get_model_loader=lambda config: None)
    module(
        "vllm.model_executor.model_loader.reload",
        initialize_layerwise_reload=lambda model: loader_calls.append("initialize"),
        finalize_layerwise_reload=lambda model, config: loader_calls.append("finalize"),
    )
    module("vllm.model_executor.model_loader.weight_utils", remap_moe_expert_weights=lambda state, params: state)
    module("prime_rl.utils.nccl", disable_nccl_p2p_if_unavailable=lambda: None)
    # Skip unrelated model-family import-time GPU patches in the package initializer.
    module("prime_rl.inference.vllm.worker").__path__ = [
        str(Path(__file__).parents[2] / "src/prime_rl/inference/vllm/worker")
    ]
    from prime_rl.inference.request_consistency import VllmReloadPort
    from prime_rl.inference.vllm.worker import native_bf16, native_bf16_nccl
    from prime_rl.inference.vllm.worker import nccl as receiver_module
    from prime_rl.utils.request_consistency import RequestConsistency

    receiver_module.disable_nccl_p2p_if_unavailable = lambda: None
    torch.cuda.device_count = lambda: 1
    torch.cuda.synchronize = lambda device: None
    mismatched = object.__new__(receiver_module.NCCLWeightBroadcastReceiver)
    mismatched.communicator = NS(device="cpu", broadcast=lambda tensor, src: tensor.fill_(99))
    with pytest.raises(ValueError, match="announced frame count"):
        list(mismatched.receive_state_dict(NS(frame_count=2)))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2, 3, dtype=torch.bfloat16))
            self.layer = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)

        def load_weights(self, iterator):
            assert value._native_reloading and value._native_owner.status == "loading"
            self.load_state_dict(dict(iterator))

    value = native_bf16_nccl.NativeBF16NCCLWorker()
    value.rank, value.device = 0, torch.device("cpu", 0)
    value.model_runner = NS(model=Model(), model_config=NS(model=str(parent), hf_config=NS(num_hidden_layers=1)))
    value.model_runner.model.load_state_dict(load_file(parent / "model.safetensors"))
    value.vllm_config = NS(
        parallel_config=NS(data_parallel_size=1, pipeline_parallel_size=1, tensor_parallel_size=1),
        model_config=NS(quantization=None, hf_config=NS(model_type="qwen3")),
        lora_config=None,
        speculative_config=None,
        kv_transfer_config=None,
        additional_config={"native_bf16": options},
    )
    # The unavailable provider installation is a declared control fixture. The
    # production initialize/reload/close owner and physical load methods run intact.
    native_bf16.NativeBF16Process = lambda *args: NS(verify_provider=lambda: None)
    adapters = []

    class Adapter:
        def __init__(self, generation):
            self.closed = False
            self.calls = {"0": {"dense": int(generation > 0), "varlen": 0, "tokens": int(generation > 0)}}

        def close(self):
            assert not self.closed
            self.closed = True

    def install():
        load = value._native_load()
        value._native_owner.activate(load)
        value._native_adapter = Adapter(load["generation"])
        adapters.append(value._native_adapter)
        state = copy.deepcopy(template)
        state["process"].update(pid=os.getpid(), load=load)
        state["process"]["blas"].update(pid=os.getpid(), load=load)
        value._cpu_state = state
        emit_native("native_bf16_sampler_loaded", state=state)
        return copy.deepcopy(state)

    def state():
        value._native_owner.observe(value._native_load())
        assert not value._native_adapter.closed
        return copy.deepcopy(value._cpu_state)

    value._native_install, value._native_state = install, state
    owner = str(uuid.uuid4())

    class Engine:
        output_processor = NS(request_states={})

        async def collective_rpc(self, method, args=()):
            return [getattr(value, method)(*args)]

        async def pause_generation(self, **kwargs):
            pass

        async def reset_prefix_cache(self, **kwargs):
            return True

        async def resume_generation(self):
            pass

    async def run():
        engine = Engine()
        port = VllmReloadPort(engine, owner, native_bf16=options, transport="nccl")
        await port.initialize()
        gate = RequestConsistency(
            port, 10, on_close=port.record_native_bf16_close, on_poison=port.record_poison, transport="nccl"
        )
        contract = dict(
            host="cpu",
            port=29501,
            rank_offset=index,
            inference_world_size=2,
            timeout=10,
            quantize_in_weight_transfer=False,
        )
        value.device = torch.device("cpu", 1)
        with pytest.raises(ValueError, match="isolated GPU"):
            value.request_consistent_init_broadcaster(contract, owner)
        value.device = torch.device("cpu", 0)
        await gate.initialize_transport(contract)
        with pytest.raises(ValueError, match="fresh owned lifetime"):
            value.request_consistent_init_broadcaster(contract, owner)
        with pytest.raises(ValueError, match="owned request-drained"):
            value.update_weights_from_path("unused")
        with pytest.raises(ValueError, match="hold the native reload owner"):
            value._receive_transfer(None)
        for step in (0, 1):
            transfer = await asyncio.to_thread(
                nccl.wait_transfer_for_step,
                root / "run/broadcasts" / f"step_{step + retained_step}",
                observation_id=os.environ[obs.ID_ENV],
                timeout=10,
            )
            request = nccl.NCCLReloadRequest(
                str(uuid.uuid4()),
                transfer["directory"],
                transfer["descriptor"]["transfer_id"],
                transfer["descriptor_sha256"],
                step + retained_step,
                step,
            )
            await gate.reload(request)
            assert value._native_owner.status == "active" and value._native_reloading is False
            assert all(adapter.closed for adapter in adapters[:-1]) and not adapters[-1].closed
            sampled = sample()
            sampled.token_ids[-1] += 2 * step + index
            async with gate.request() as lease:
                ordinary = await obs.request_started(
                    engine,
                    NS(stream=False, features=None, token_ids=sampled.token_ids[:2], cache_salt="1"),
                    f"replica-{index}-generation-{step + 1}",
                    consistency=dict(
                        weight_update_consistency="request_drain",
                        consistency_generation=step + 1,
                        consistency_engine_id=owner,
                    ),
                )
                native = await native_request_started(engine, ordinary, options)
                lease.mark_submitted()
                output = NS(
                    outputs=[
                        NS(
                            token_ids=sampled.token_ids[2:],
                            logprobs=[{sampled.token_ids[2]: NS(logprob=sampled.logprobs[2])}],
                        )
                    ]
                )
                lease.mark_terminal()
                await obs.request_completed(engine, ordinary, output)
                await native_request_completed(engine, native)
            results.put(("sample", step + 1, sampled))
        close_id = str(uuid.uuid4())
        closed = await gate.close(close_id, 2)
        assert all(adapter.closed for adapter in adapters) and len(adapters) == 3
        assert loader_calls == ["initialize", "finalize"] * 2
        results.put(
            (
                "closed",
                {
                    "engine_id": owner,
                    "close_id": close_id,
                    "generation": 2,
                    "closure_receipt": closed["closure_receipt"],
                },
            )
        )

    asyncio.run(run())


@pytest.mark.parametrize("retained_step", [0, 3])
def test_two_real_worker_processes_join_native_nccl_completion(tmp_path, monkeypatch, retained_step):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(obs.ENV, str(tmp_path / "journals"))
    identity = str(uuid.uuid4())
    monkeypatch.setenv(obs.ID_ENV, identity)
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")
    options = dict(
        provider_sha256="a" * 64,
        interface_sha256="b" * 64,
        trainer_runtime_sha256="c" * 64,
        sampler_runtime_sha256="d" * 64,
        blas_preference="cublas",
        sampler_linear="torch",
    )
    templates, _ = completion_rows(options)
    sampler_template = next(
        row["payload"]["state"] for row in templates if row["event"] == "native_bf16_sampler_loaded"
    )
    trainer = copy.deepcopy(next(row["payload"] for row in templates if row["event"] == "native_bf16_trainer_loaded"))
    parent = tmp_path / "parent"
    parent.mkdir()
    weights = {name: torch.ones(2, 3, dtype=torch.bfloat16) for name in ("weight", "layer.weight")}
    save_file(weights, parent / "model.safetensors")
    (parent / "config.json").write_text('{"model_type":"qwen3","num_hidden_layers":1}')
    trainer["state"].update(pid=os.getpid())
    trainer["state"]["load"].update(pid=os.getpid(), parent=obs.checkpoint_manifest(parent), observation_id=identity)
    recovery_document = {
        "restore": {
            "step": retained_step,
            "trainer": {
                "receipt": {
                    "receipt": "cpu-retained-checkpoint",
                    "payload": {"evidence": {"scope": "CPU trainer control fixture"}},
                }
            },
        }
    }
    if retained_step:
        trainer["step"] = retained_step
        trainer["state"]["load"].update(
            kind="native_trainer_restored_checkpoint",
            checkpoint_step=retained_step,
            source_receipt="cpu-retained-checkpoint",
            evidence={"scope": "CPU trainer control fixture"},
            recovery_sha256=obs.digest(recovery_document),
        )
    trainer["state"]["blas"].update(pid=os.getpid(), load=trainer["state"]["load"])
    obs.emit("prepared_trainer_started", rank=0, world_size=1, parent=str(parent))
    emit_native("native_bf16_trainer_loaded", **trainer)
    context = multiprocessing.get_context("fork")
    wires, results = [context.Queue() for _ in range(2)], [context.Queue() for _ in range(2)]
    processes = [
        context.Process(
            target=cpu_policy,
            args=(parent, tmp_path, index, options, sampler_template, wires[index], results[index], retained_step),
        )
        for index in range(2)
    ]
    for process in processes:
        process.start()

    class Sender:
        device = torch.device("cpu")

        def broadcast(self, tensor, src):
            # uint16 preserves BF16 bits across multiprocessing's NumPy boundary.
            array = tensor.view(torch.uint16).numpy() if tensor.dtype == torch.bfloat16 else tensor.numpy()
            for wire in wires:
                wire.put(array.copy())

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
        "torch": NS(cuda=NS(synchronize=lambda device: None)),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(sender_path), "exec"), scope)

    def broadcast_weights(model, absolute_step, hasher):
        broadcast_integer(2, Sender())
        for name, tensor in weights.items():
            broadcast_state_dict({name: tensor + absolute_step - retained_step + 1}, Sender(), hasher)

    sender = NS(
        world=NS(is_master=True, world_size=1),
        native_schema=nccl.parent_schema(parent),
        config=NS(inference_world_size=2, timeout=10),
        multi_run_manager=NS(used_idxs=[0], ready_to_update={0: True}, idx_2_id={0: "test-run"}),
        nccl_broadcast_sender=NS(communicator=Sender(), broadcast_weights=broadcast_weights),
    )
    # Supply the BF16 buffer interpretation at the receiver's transport boundary.
    transfers = []
    try:
        for step in (0, 1):
            directory = tmp_path / "run/broadcasts" / f"step_{step + retained_step}"
            scope["_native_broadcast"](
                sender, NS(config=NS(num_hidden_layers=1)), step + retained_step, [(0, directory)], step
            )
            transfer = nccl.transfer_for_step(directory, observation_id=identity)
            transfers.append(transfer)
            batch = []
            for result in results:
                kind, generation, sampled = result.get(timeout=10)
                assert kind == "sample" and generation == step + 1
                batch.append(sampled)
            record_batch(step + retained_step + 1, batch)
            for event in ("forward_start", "forward_end", "optimizer_start", "optimizer_complete"):
                emit_native(
                    "native_bf16_trainer_" + event,
                    **{
                        **trainer,
                        "step": step + retained_step + 1,
                        "micro_step": 0 if event.startswith("forward") else None,
                    },
                )
            obs.emit("prepared_trainer_optimizer_step", rank=0, world_size=1, step=step + retained_step + 1)
        for result in results:
            kind, payload = result.get(timeout=10)
            assert kind == "closed"
            obs.emit("request_consistency_close_acknowledged", **payload)
        for process in processes:
            process.join(timeout=10)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)
        for queue in wires + results:
            queue.close()
    checkpoint, export = tmp_path / "checkpoint", tmp_path / "export"
    checkpoint.mkdir()
    export.mkdir()
    (checkpoint / ".metadata").write_bytes(b"CPU lifecycle fixture")
    (checkpoint / "rank0.distcp").write_bytes(b"CPU lifecycle fixture")
    save_file(weights, export / "model.safetensors")
    (export / "config.json").write_text("{}")
    for kind, path in (("checkpoint", checkpoint), ("export", export)):
        obs.emit("prepared_trainer_final_" + kind, rank=0, world_size=1, step=retained_step + 2, path=str(path))
    emit_native("native_bf16_trainer_closed", **{**trainer, "step": retained_step + 2})
    handoff = tmp_path / "handoff.json"
    handoff.write_text('{"scope":"CPU lifecycle fixture, no GPU or training execution"}')
    report = {
        "scope": "CPU lifecycle fixture; declared controls and saves, no GPU/training qualification",
        "qualified": False,
        "gpu_execution": False,
        "prepared": {"directory": str(tmp_path), "files": {}, "handoff": prepared.pin(handoff)},
        "readback_config": None,
        "source": prepared.source_inventory(),
        "parent": prepared.inventory(parent),
        "observation_id": identity,
        "observation_directory": str(tmp_path / "journals"),
        "runtime": None,
        "configured": {
            "max_steps": retained_step + 2,
            "trainer_ranks": [0],
            "parent_directory": str(parent),
            "checkpoint_path": str(checkpoint),
            "export_path": str(export),
            "native_bf16": options,
            "policy_replicas": 2,
        },
    }
    monkeypatch.delenv(obs.ID_ENV)
    if retained_step:
        # A partial two-update CPU trace exercises the unchanged real transfer
        # path. The prepared recovery scope still requires >=3 remaining steps.
        from prime_rl.utils.native_bf16_completion import join_native_completion

        configured = report["configured"]
        configured["recovery"] = recovery_document
        rows = obs.read_journals(report["observation_directory"])
        verified = obs.verify(report["observation_directory"], identity)
        updates, _ = prepared.join_completion(rows, identity, configured)
        native = join_native_completion(rows, configured)
        joined = nccl.verify_transfers(rows, observation_id=identity)
        assert updates["first_step"] == retained_step + 1 and updates["attempt_updates"] == 2
        assert {sample["step"] for sample in verified["joined_samples"]} == {retained_step + 1, retained_step + 2}
        descriptors = sorted(
            (row["payload"]["transfer"]["descriptor"] for row in joined.values()), key=lambda value: value["step"]
        )
        assert [(value["step"], value["optimizer_steps_completed"], value["update_kind"]) for value in descriptors] == [
            (retained_step, 0, "startup"),
            (retained_step + 1, 1, "optimizer_update"),
        ]
        assert all(value["requested_generations"] == [1, 2] for value in native["replicas"].values())
        return
    prepared.collect_completion(
        report,
        {
            "outcome": "awaiting_independent_completion_checks",
            "native_exit_code": 0,
            "owned_processes_stopped": True,
            "cleanup_error": None,
            "final_drain_error": None,
        },
    )
    assert report["status"] == "completed" and len(report["transfer_receipts"]) == 2
    assert report["observation"]["samples_from_observed_trainer_reload"] == 2
    assert len(report["native_bf16"]["replicas"]) == 2
    assert all(row["requested_generations"] == [1, 2] for row in report["native_bf16"]["replicas"].values())
    (tmp_path / "CPU_COMPLETION.json").write_text(json.dumps(report, indent=2) + "\n")
