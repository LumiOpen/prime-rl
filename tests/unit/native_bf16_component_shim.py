"""CPU role processes with declared BF16 controls; never GPU or numerical evidence."""

import asyncio
import copy
import json
import os
import subprocess
import sys
import threading
import time
import tomllib
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace as NS
from urllib.parse import urlsplit

from safetensors.torch import save_file

from prime_rl.configs.inference import InferenceConfig
from prime_rl.inference.request_consistency import VllmReloadPort, bind_worker, reload_worker
from prime_rl.inference.server import setup_vllm_env
from prime_rl.utils import rl_observation as obs
from prime_rl.utils.native_bf16 import emit_native, native_request_completed, native_request_started
from prime_rl.utils.request_consistency import ReloadRequest, RequestConsistency
from tests.unit.inference.test_request_consistency_integration import worker
from tests.unit.test_native_bf16 import completion_rows
from tests.unit.test_rl_observation import record_batch, sample


def trainer(root, report, template, fault):
    plan = report["plan"]
    if "LOCAL_RANK" not in os.environ:
        children = [
            subprocess.Popen(
                [sys.executable, sys.argv[0], str(root), "trainer", fault],
                env={**os.environ, "LOCAL_RANK": str(rank), "LOCAL_WORLD_SIZE": str(plan["gpus_per_node"])},
            )
            for rank in range(plan["gpus_per_node"])
        ]
        assert all(child.wait() == 0 for child in children)
        return
    rank = int(os.environ["SLURM_PROCID"]) * plan["gpus_per_node"] + int(os.environ["LOCAL_RANK"])
    common = {"rank": rank, "world_size": plan["trainer_world_size"]}
    attribution = obs.prepared_worker_identity()
    if fault == "wrong_rank_owner" and rank == 0:
        attribution["task"] = 99
    obs.emit(
        "prepared_trainer_started",
        parent=report["parent"]["directory"],
        trainer_module=report["runtime"]["module_origins"]["prime_rl.trainer.rl.train"],
        python_executable=report["runtime"]["python_executable"],
        python_prefix=report["runtime"]["python_prefix"],
        prepared_worker=attribution,
        **common,
    )
    template.update(common)
    state = template["state"]
    state.update(pid=os.getpid(), rank=rank)
    state["load"].update(
        pid=os.getpid(),
        rank=rank,
        parent=obs.checkpoint_manifest(report["parent"]["directory"]),
        observation_id=report["observation_id"],
    )
    state["blas"].update(pid=os.getpid(), rank=rank, load=copy.deepcopy(state["load"]))
    if fault == "wrong_provider" and rank == 0:
        template["provider"]["compiled_provider"]["sha256"] = "e" * 64
    emit_native("native_bf16_trainer_loaded", **template)
    for step in range(1, plan["max_steps"] + 1):
        for event in ("forward_start", "forward_end", "optimizer_start", "optimizer_complete"):
            if fault == "missing_forward" and rank == 0 and event == "forward_end":
                continue
            emit_native(
                "native_bf16_trainer_" + event,
                **{**template, "step": step, "micro_step": 0 if event.startswith("forward") else None},
            )
        obs.emit("prepared_trainer_optimizer_step", step=step, **common)
    for kind, key in (("checkpoint", "checkpoint_path"), ("export", "export_path")):
        path = Path(report["configured"][key])
        path.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            if kind == "checkpoint":
                (path / ".metadata").write_bytes(b"CPU fixture metadata")
                (path / "rank0.distcp").write_bytes(b"CPU fixture checkpoint")
            else:
                (path / "model.safetensors").write_bytes(b"CPU fixture export")
                (path / "config.json").write_text("{}")
        obs.emit("prepared_trainer_final_" + kind, step=plan["max_steps"], path=str(path), **common)
    emit_native("native_bf16_trainer_closed", **{**template, "step": plan["max_steps"]})
    time.sleep(0.2)


async def inference(root, report, template, fault):
    config = InferenceConfig.model_validate(tomllib.loads((root / "inference.toml").read_text()))
    inherited = os.environ.get("VLLM_ROCM_USE_SKINNY_GEMM", "<unset>")
    setup_vllm_env(config)
    assert os.environ["VLLM_ROCM_USE_SKINNY_GEMM"] == "0"
    assert os.environ["PRIME_RL_NATIVE_BF16_SKINNY_BEFORE"] == inherited
    (root / "sampler-environment.json").write_text(
        json.dumps(
            dict(
                before=inherited,
                selected=os.environ["VLLM_ROCM_USE_SKINNY_GEMM"],
                devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                blas_environment=os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT"),
            )
        )
    )
    value = worker(Path(report["parent"]["directory"]))
    options, owner = report["configured"]["native_bf16"], str(uuid.uuid4())
    calls = {"0": {"dense": 1, "varlen": 1, "tokens": 3}}

    def state_for(physical):
        state = copy.deepcopy(template)
        load = {**physical, "pid": os.getpid(), "weight_receipt": obs.worker_state(value)["receipt"]}
        state["process"].update(pid=os.getpid(), load=load)
        state["process"]["blas"].update(pid=os.getpid(), load=load)
        state["process"]["linear_environment"]["before"] = inherited
        return state

    class Engine:
        output_processor = NS(request_states={})

        async def pause_generation(self, **kwargs):
            pass

        async def reset_prefix_cache(self, **kwargs):
            return True

        async def resume_generation(self):
            pass

        async def collective_rpc(self, method, args=()):
            if method == "request_consistency_bind":
                self.physical = bind_worker(value, *args)
                return [self.physical]
            if method == "native_bf16_initialize":
                self.native = state_for(self.physical)
                emit_native("native_bf16_sampler_loaded", state=self.native)
                return [self.native]
            if method == "request_consistent_update_weights":
                emit_native("native_bf16_sampler_generation_closed", state=self.native, calls=calls)
                self.physical = reload_worker(value, *args)
                self.native = state_for(self.physical)
                emit_native("native_bf16_sampler_loaded", state=self.native)
                return [self.physical]
            if method == "rl_observation_state":
                return [copy.deepcopy(obs.worker_state(value))]
            if method == "native_bf16_state":
                return [copy.deepcopy(self.native)]
            assert method == "native_bf16_close"
            receipt = emit_native("native_bf16_sampler_closed", state=self.native, calls=calls)
            return [
                dict(state=self.native, receipt=receipt, owner=args[0], generation=args[1], rank=0, pid=os.getpid())
            ]

    engine = Engine()
    port = VllmReloadPort(engine, owner, native_bf16=options)
    await port.initialize()
    gate = RequestConsistency(port, 2, on_close=port.record_native_bf16_close, on_poison=port.record_poison)

    class Status(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(dict(mode="request_drain", state="open", engine_id=owner)).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", urlsplit(report["plan"]["policy_endpoint"]).port), Status)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    while not (root / "go").exists():
        await asyncio.sleep(0.01)
    generation = 0
    for step in range(1, report["configured"]["max_steps"] + 1):
        s = sample()
        s.token_ids[-1] += generation
        async with gate.request() as lease:
            ordinary = await obs.request_started(
                engine,
                NS(stream=False, features=None, token_ids=s.token_ids[:2], cache_salt="1"),
                f"request-{step}",
                consistency=dict(
                    weight_update_consistency="request_drain",
                    consistency_generation=generation,
                    consistency_engine_id=owner,
                ),
            )
            native = await native_request_started(engine, ordinary, options)
            lease.mark_submitted()
            output = NS(outputs=[NS(token_ids=s.token_ids[2:], logprobs=[{s.token_ids[2]: NS(logprob=s.logprobs[2])}])])
            lease.mark_terminal()
            await obs.request_completed(engine, ordinary, output)
            await native_request_completed(engine, native)
        record_batch(step, [s])
        if step == 1 and fault != "no_reload":
            target = root / "run/broadcasts/step_1"
            target.mkdir(parents=True)
            save_file(
                {name: parameter.detach() + 1 for name, parameter in value.model_runner.model.named_parameters()},
                target / "model.safetensors",
            )
            obs.observe_broadcast(target, "run", 1, "test-run")
            await gate.reload(
                ReloadRequest("reload-1", str(target), obs.checkpoint_manifest(target)["content_sha256"], 1, 0)
            )
            generation = 1
    close_id = str(uuid.uuid4())
    closed = await gate.close(close_id, generation)
    (root / "ack.json").write_text(
        json.dumps(
            dict(engine_id=owner, close_id=close_id, generation=generation, closure_receipt=closed["closure_receipt"])
        )
    )
    while True:
        await asyncio.sleep(0.1)


def main(root, role, fault, report):
    os.chdir(root)
    rows, _ = completion_rows(copy.deepcopy(report["configured"]["native_bf16"]))
    if role == "trainer":
        template = next(row["payload"] for row in rows if row["event"] == "native_bf16_trainer_loaded")
        trainer(root, report, template, fault)
    elif role == "inference":
        template = next(row["payload"]["state"] for row in rows if row["event"] == "native_bf16_sampler_loaded")
        asyncio.run(inference(root, report, template, fault))
