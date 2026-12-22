"""CPU configuration and lifecycle contracts; no GPU numerical qualification."""

import asyncio
import copy
import os
import subprocess
import sys
import uuid
from types import SimpleNamespace as NS

import pytest
import torch

from prime_rl.configs.inference import InferenceConfig
from prime_rl.configs.rl import RLConfig
from prime_rl.configs.shared import NativeBF16Config
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.inference.shared_fa2 import SharedFA2Attention
from prime_rl.utils.attention_observer import ENVIRONMENT_KEYS, SOURCE_FILES, source_pin
from prime_rl.utils.native_bf16 import GenerationOwner, NativeBF16Process, sampler_environment, validate_profile
from prime_rl.utils.native_bf16_completion import join_native_completion
from prime_rl.utils.native_bf16_recipe import recipe_from_receipts
from prime_rl.utils.parity_blas import ProcessBlasPreference
from prime_rl.utils.rl_observation import digest
from tests.unit.test_parity_blas import linear_controls


@pytest.fixture
def recipe():
    return dict(
        provider_sha256="a" * 64,
        interface_sha256="b" * 64,
        trainer_runtime_sha256="c" * 64,
        sampler_runtime_sha256="d" * 64,
        blas_preference="cublas",
        sampler_linear="torch",
    )


def configs(recipe):
    return {
        "weight_broadcast": {"type": "filesystem"},
        "trainer": {
            "native_bf16": dict(recipe),
            "model": {"impl": "hf", "attn": "flash_attention_2", "compile": None},
            "enable_token_export": True,
            "weight_broadcast": {"type": "filesystem"},
            "optim": {"lr": 1e-6},
        },
        "inference": {
            "native_bf16": dict(recipe),
            "model": {"dtype": "bfloat16", "enforce_eager": True},
            "preserve_hf_qwen3_ops": True,
            "enable_fp32_lm_head": True,
            "enable_prefix_caching": False,
            "weight_update_consistency": "request_drain",
            "weight_broadcast": {"type": "filesystem"},
            "vllm_extra": {
                "model_impl": "transformers",
                "attention_backend": "TRITON_ATTN",
                "enable_chunked_prefill": False,
            },
        },
        "orchestrator": {"train": {"env": [{"id": "reverse-text"}]}},
    }


def test_native_config_is_explicit_matched_and_preserves_optimizer_dtypes_and_head(recipe):
    assert TrainerConfig().native_bf16 is None and InferenceConfig().native_bf16 is None
    before = TrainerConfig()
    authored = configs(recipe)
    configured = RLConfig.model_validate(authored)
    assert configured.trainer.optim.lr == 1e-6
    assert configured.trainer.model.optimization_dtype == before.model.optimization_dtype
    assert configured.trainer.model.reduce_dtype == before.model.reduce_dtype
    assert configured.trainer.model.compute_dtype == "bfloat16"
    assert configured.trainer.model.enable_fp32_lm_head == before.model.enable_fp32_lm_head
    assert configured.trainer.model.fused_lm_head_token_chunk_size == before.model.fused_lm_head_token_chunk_size
    assert configured.inference.to_vllm().additional_config["native_bf16"] == recipe
    assert configured.trainer.native_bf16 == configured.inference.native_bf16
    for field in recipe:
        broken = dict(recipe)
        del broken[field]
        with pytest.raises(ValueError):
            NativeBF16Config.model_validate(broken)
    for role in ("trainer", "inference"):
        broken = copy.deepcopy(authored)
        broken[role]["native_bf16"] = None
        with pytest.raises(ValueError, match="identical explicit"):
            RLConfig.model_validate(broken)
    broken = copy.deepcopy(authored)
    broken["inference"]["native_bf16"]["provider_sha256"] = "e" * 64
    with pytest.raises(ValueError, match="identical explicit"):
        RLConfig.model_validate(broken)


@pytest.mark.parametrize(
    "field,value",
    [("weight_update_consistency", "async"), ("enable_fp32_lm_head", False), ("enable_prefix_caching", True)],
)
def test_native_rejects_unsupported_sampler_semantics(recipe, field, value):
    data = configs(recipe)["inference"]
    data[field] = value
    with pytest.raises(ValueError, match="native_bf16"):
        InferenceConfig.model_validate(data)


@pytest.mark.parametrize("arch", ["gfx90a", "gfx942"])
def test_environment_and_pinned_profile_are_explicit_and_fail_on_drift(recipe, arch):
    inherited = {"PYTHONPATH": "/inherited", "VLLM_ROCM_USE_SKINNY_GEMM": "1"}
    selected = sampler_environment(inherited)
    assert inherited["VLLM_ROCM_USE_SKINNY_GEMM"] == "1"
    assert selected == {**inherited, "VLLM_ROCM_USE_SKINNY_GEMM": "0", "PRIME_RL_NATIVE_BF16_SKINNY_BEFORE": "1"}
    with pytest.raises(ValueError, match="already bound"):
        sampler_environment(selected)
    with pytest.raises(ValueError, match="parity-plan"):
        sampler_environment({"PRIME_RL_PARITY_PLAN": "/plan"})
    profile = {
        "hip": "test",
        "gcn_arch": arch + ":sramecc+",
        "sources": {"flash_attn/flash_attn_interface.py": "b" * 64},
    }
    other_arch = "gfx90a" if arch == "gfx942" else "gfx942"
    recipe["sampler_runtime_sha256"] = digest({**profile, "gcn_arch": other_arch + ":sramecc+"})
    with pytest.raises(ValueError, match="role profile"):
        validate_profile(recipe, "sampler", profile)
    recipe["sampler_runtime_sha256"] = digest(profile)
    assert validate_profile(recipe, "sampler", profile) == profile
    with pytest.raises(ValueError, match="role profile"):
        validate_profile(recipe, "trainer", profile)
    with pytest.raises(ValueError, match="role profile"):
        validate_profile(recipe, "sampler", {**profile, "hip": "changed"})
    for mutation, error in [
        ({"gcn_arch": "gfx950"}, "pinned ROCm"),
        ({"hip": None}, "pinned ROCm"),
        ({"sources": {"flash_attn/flash_attn_interface.py": "e" * 64}}, "interface source"),
    ]:
        changed = {**profile, **mutation}
        recipe["sampler_runtime_sha256"] = digest(changed)
        with pytest.raises(ValueError, match=error):
            validate_profile(recipe, "sampler", changed)


def test_standalone_sampler_entrypoint_sets_controls_before_import(recipe):
    import json

    code = """
import importlib.abc, importlib.util, json, os, sys
from prime_rl.configs.inference import InferenceConfig
from prime_rl.entrypoints.inference import inference_local

class ServerBoundary(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "prime_rl.inference.vllm.server":
            assert os.environ["VLLM_ROCM_USE_SKINNY_GEMM"] == "0"
            assert os.environ["PRIME_RL_NATIVE_BF16_SKINNY_BEFORE"] == "1"
            assert os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] == "1"
            assert not any(name == "vllm" or name.startswith("vllm.") for name in sys.modules)
            return importlib.util.spec_from_loader(fullname, self)
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        module.server = lambda config, vllm_extra: print("pre-import controls observed")

sys.meta_path.insert(0, ServerBoundary())
inference_local(InferenceConfig.model_validate(json.loads(sys.argv[1])))
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, json.dumps(configs(recipe)["inference"])],
        env={**os.environ, "VLLM_ROCM_USE_SKINNY_GEMM": "1", "TORCH_BLAS_PREFER_HIPBLASLT": "1"},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "pre-import controls observed" in result.stdout


def test_generation_owner_requires_ordered_loads_and_never_recovers_from_poison():
    initial = {"owner": "engine", "rank": 0, "pid": 11, "generation": 0, "weight_receipt": "initial"}
    owner = GenerationOwner("engine", 0, 11)
    owner.activate(initial)
    initial["weight_receipt"] = "mutated"
    with pytest.raises(ValueError):
        owner.observe(initial)
    bound = copy.deepcopy(owner.load)
    for mutation in ({"owner": "other"}, {"pid": 12}, {"generation": 1}):
        with pytest.raises(ValueError):
            owner.observe({**bound, **mutation})
    with pytest.raises(ValueError):
        owner.begin_reload("other", 0)
    owner.begin_reload("engine", 0)
    with pytest.raises(ValueError):
        owner.observe(bound)
    with pytest.raises(ValueError):
        owner.activate({**bound, "generation": 2})
    owner.activate({**bound, "generation": 1})
    owner.close("engine", 1)
    owner.close("engine", 1)
    with pytest.raises(ValueError):
        owner.close("engine", 0)
    owner.poison()
    for action in (lambda: owner.close("engine", 1), lambda: owner.activate({**bound, "generation": 2})):
        with pytest.raises(ValueError):
            action()


@pytest.mark.parametrize("arch", ["gfx90a", "gfx942"])
def test_ops_recipe_generator_keeps_distinct_actual_role_profiles(recipe, arch):
    runtime = {
        "packages": {},
        "sources": {name: "b" * 64 for names in SOURCE_FILES.values() for name in names},
        "torch": "test",
        "hip": "test",
        "environment": {name: None for name in ENVIRONMENT_KEYS},
        "device_name": "fixture",
        "capability": [9, 0],
        "gcn_arch": arch,
        "deterministic_algorithms": False,
        "float32_matmul_precision": "highest",
    }
    provider = {
        "provider_module": "flash_attn_2_cuda",
        "compiled_provider": {"sha256": recipe["provider_sha256"], "path": "/provider.so", "bytes": 123},
        "interface": {"sha256": recipe["interface_sha256"], "path": "/interface.py", "bytes": 45},
        "use_triton_rocm": False,
    }
    trainer = {"runtime": runtime, "provider": provider}
    sampler = copy.deepcopy(trainer)
    sampler["runtime"]["environment"]["VLLM_ROCM_USE_SKINNY_GEMM"] = "0"
    generated = recipe_from_receipts(trainer, sampler)
    assert generated["trainer_runtime_sha256"] == digest(runtime)
    assert generated["sampler_runtime_sha256"] == digest(sampler["runtime"])
    assert generated["trainer_runtime_sha256"] != generated["sampler_runtime_sha256"]
    assert generated["blas_preference"] == "cublas" and generated["sampler_linear"] == "torch"
    assert generated["provider_sha256"] == recipe["provider_sha256"]
    assert generated["interface_sha256"] == recipe["interface_sha256"]
    for role, receipt in (("trainer", trainer), ("sampler", sampler)):
        assert validate_profile(generated, role, receipt["runtime"]) == receipt["runtime"]
        for mutation, error in [
            ({"gcn_arch": "gfx950"}, "pinned ROCm"),
            ({"hip": None}, "pinned ROCm"),
            ({"sources": {**runtime["sources"], "flash_attn/flash_attn_interface.py": "e" * 64}}, "interface source"),
        ]:
            broken = copy.deepcopy(receipt)
            broken["runtime"].update(mutation)
            with pytest.raises(ValueError, match=error):
                recipe_from_receipts(broken if role == "trainer" else trainer, broken if role == "sampler" else sampler)
    broken = copy.deepcopy(sampler)
    broken["provider"]["compiled_provider"]["sha256"] = "e" * 64
    with pytest.raises(ValueError, match="Role provider receipts differ"):
        recipe_from_receipts(trainer, broken)
    del trainer["provider"]["compiled_provider"]["bytes"]
    with pytest.raises(ValueError, match="schema"):
        recipe_from_receipts(trainer, sampler)


@pytest.fixture
def completion(recipe):
    return completion_rows(recipe)


def completion_rows(recipe, *, transfer_sources=None, observation_id="run"):
    """Declared CPU control receipts shared by journal and component simulations."""
    profile = {"hip": "test", "gcn_arch": "gfx90a", "sources": {"flash_attn/flash_attn_interface.py": "b" * 64}}
    recipe.update(trainer_runtime_sha256=digest(profile), sampler_runtime_sha256=digest(profile))
    configured = {"native_bf16": recipe, "max_steps": 1, "trainer_ranks": [0], "parent_directory": "/parent"}
    rows = []

    def row(event, payload, pid):
        result = {
            "event": event,
            "payload": copy.deepcopy(payload),
            "host": "cpu-fixture",
            "pid": pid,
            "sequence": len(rows),
            "receipt": str(len(rows)),
            "observation_id": observation_id,
        }
        rows.append(result)
        return result

    def process(role, load):
        controls = {"tunableop_enabled": False, "environment": {}}
        return {
            "recipe": recipe,
            "recipe_sha256": digest(recipe),
            "role": role,
            "rank": 0,
            "pid": load["pid"],
            "load": load,
            "source": source_pin(NativeBF16Process),
            "runtime": profile,
            "linear_environment": {"before": "<unset>", "selected": "0"},
            "blas": {
                "role": role,
                "rank": 0,
                "pid": load["pid"],
                "load": load,
                "requested": "cublas",
                "before_activation": str(torch._C._BlasBackend.Cublaslt),
                "actual": str(torch._C._BlasBackend.Cublas),
                "source": source_pin(ProcessBlasPreference),
                "controls": controls,
                "controls_at_activation": controls,
            },
        }

    provider = {
        "compiled_provider": {"sha256": recipe["provider_sha256"]},
        "interface": {"sha256": recipe["interface_sha256"]},
        "use_triton_rocm": False,
    }
    functions = {
        key: {
            "module": "flash_attn.flash_attn_interface",
            "qualname": name,
            "source_sha256": recipe["interface_sha256"],
        }
        for key, name in (("dense", "flash_attn_func"), ("varlen", "flash_attn_varlen_func"))
    }
    state = process(
        "trainer",
        {
            "kind": "native_trainer_initial_parent",
            "rank": 0,
            "pid": 11,
            "parent": {"directory": "/parent"},
            "observation_id": observation_id,
        },
    )
    for event, step, micro in [
        ("loaded", 0, None),
        ("forward_start", 1, 0),
        ("forward_end", 1, 0),
        ("optimizer_start", 1, None),
        ("optimizer_complete", 1, None),
        ("closed", 1, None),
    ]:
        if event == "closed":
            row("prepared_trainer_final_export", {"rank": 0}, 11)
        row(
            "native_bf16_trainer_" + event,
            {
                "rank": 0,
                "world_size": 1,
                "step": step,
                "micro_step": micro,
                "state": state,
                "functions": functions,
                "provider": provider,
            },
            11,
        )
        if event == "optimizer_complete":
            row("prepared_trainer_optimizer_step", {"rank": 0, "step": step}, 11)
    generations = (0, 1) if transfer_sources is None else (0, 1, 2)
    for generation in generations:
        source = None if transfer_sources is None else transfer_sources.get(generation)
        load_source = (
            {"checkpoint_sha256": "checkpoint" + str(generation), "weight_dir": "/weights" + str(generation)}
            if source is None
            else {"weight_source": source}
        )
        state = {
            "process": process(
                "sampler",
                {
                    "owner": "engine",
                    "generation": generation,
                    "rank": 0,
                    "pid": 22,
                    "complete": True,
                    "weight_receipt": "weights" + str(generation),
                    **load_source,
                },
            ),
            "attention": {
                "layers": 1,
                "model_config": {"num_hidden_layers": 1},
                "adapter": source_pin(SharedFA2Attention),
                "provider": provider,
                "linear_controls": linear_controls(),
                **functions,
            },
        }
        row("native_bf16_sampler_loaded", {"state": state}, 22)
        worker = {
            "rank": 0,
            "pid": 22,
            "generation": generation,
            "receipt": "weights" + str(generation),
            **(
                {
                    "checkpoint": {
                        "content_sha256": "checkpoint" + str(generation),
                        "directory": "/weights" + str(generation),
                    }
                }
                if source is None
                else {"weight_source": source}
            ),
        }
        physical = {
            key: value for key, value in state["process"]["load"].items() if key not in ("pid", "weight_receipt")
        }
        row(
            "request_consistency_initialized" if generation == 0 else "request_consistent_reload_completed",
            {
                "native_bf16": [state],
                "native_bf16_initial_cache_reset": True,
                "engine_id": "engine",
                "observed_workers": [worker],
                "workers": [physical],
                "generation": generation,
                **(
                    {
                        "request": {
                            "transport": "nccl",
                            "transfer_dir": source["transfer_dir"],
                            "transfer_id": source["transfer_id"],
                            "descriptor_sha256": source["descriptor_sha256"],
                            "reload_id": "reload-" + str(generation),
                            "expected_generation": generation - 1,
                            "step": generation - 1,
                        }
                    }
                    if source is not None
                    else {}
                ),
            },
            33,
        )
        if transfer_sources is not None and generation == 0:
            row(
                "native_bf16_sampler_generation_closed",
                {"state": state, "calls": {"0": {"dense": 0, "varlen": 0, "tokens": 0}}},
                22,
            )
            continue
        started = row(
            "request_started",
            {"workers": [worker], "consistency_generation": generation, "request_id": str(generation)},
            33,
        )
        native = row(
            "native_bf16_request_started",
            {"ordinary_start_receipt": started["receipt"], "request_id": str(generation), "states": [state]},
            33,
        )
        row("request_completed", {"start_receipt": started["receipt"], "workers": [worker], "samples": ["sample"]}, 33)
        row("native_bf16_request_completed", {**native["payload"], "native_start_receipt": native["receipt"]}, 33)
        closed = row(
            "native_bf16_sampler_" + ("generation_closed" if generation != generations[-1] else "closed"),
            {"state": state, "calls": {"0": {"dense": 1, "varlen": 3, "tokens": 5}}},
            22,
        )
    row(
        "request_consistency_closed",
        {
            "engine_id": "engine",
            "generation": generations[-1],
            "native_bf16": [{"receipt": closed["receipt"], "state": state}],
        },
        33,
    )
    return rows, configured


def test_native_nccl_completion_uses_journal_launch_without_ambient_environment(recipe, tmp_path, monkeypatch):
    from prime_rl.utils import nccl_observation as nccl
    from prime_rl.utils.rl_observation import ID_ENV

    identity = str(uuid.uuid4())
    monkeypatch.setenv(ID_ENV, identity)
    sources = {}
    for step in (0, 1):
        transfer = nccl.create_transfer(
            tmp_path / "run" / "broadcasts" / f"step_{step}",
            step=step,
            optimizer_steps_completed=step,
            receiver_count=1,
            frame_count=1,
            schema={"weight": {"shape": [1], "dtype": "BF16"}},
        )
        sources[step + 1] = {
            "transport": "nccl",
            "transfer_id": transfer["descriptor"]["transfer_id"],
            "transfer_dir": transfer["directory"],
            "descriptor_sha256": transfer["descriptor_sha256"],
            "sender_receipt": "a" * 64,
            "stream_sha256": "b" * 64,
            "schema_sha256": transfer["descriptor"]["schema_sha256"],
        }
    rows, configured = completion_rows(recipe, transfer_sources=sources, observation_id=identity)
    monkeypatch.delenv(ID_ENV)
    result = join_native_completion(rows, configured)
    assert result["requested_generations"] == [1, 2]
    assert result["qualification"] == "unassessed"
    phase = next(row for row in rows if row["event"] == "request_consistent_reload_completed")
    phase["payload"]["request"]["descriptor_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="requested identity"):
        join_native_completion(rows, configured)


def test_complete_native_receipts_remain_unqualified(completion):
    rows, configured = completion
    report = join_native_completion(rows, configured)
    assert report["qualification"] == "unassessed" and report["requested_generations"] == [0, 1]


def test_native_36_layer_receipts_pass_real_ordinary_journal_and_completion_chain(completion, tmp_path, monkeypatch):
    """Real CPU loads and journal wire format; declared control fixtures never qualify GPU arithmetic."""
    from safetensors.torch import save_file

    from prime_rl.inference.request_consistency import VllmReloadPort, bind_worker, reload_worker
    from prime_rl.utils import rl_observation as obs
    from prime_rl.utils.native_bf16 import emit_native, json_value, native_request_completed, native_request_started
    from prime_rl.utils.request_consistency import ReloadRequest, RequestConsistency
    from tests.unit.inference.test_request_consistency_integration import checkpoint, worker
    from tests.unit.test_rl_observation import record_batch, sample

    rows, configured = completion
    configured = copy.deepcopy(configured)
    options = configured["native_bf16"]
    native_template = next(row["payload"]["state"] for row in rows if row["event"] == "native_bf16_sampler_loaded")
    trainer_template = next(row["payload"] for row in rows if row["event"] == "native_bf16_trainer_loaded")
    monkeypatch.chdir(tmp_path)
    directory, identity, owner = tmp_path / "journals", str(uuid.uuid4()), str(uuid.uuid4())
    monkeypatch.setenv(obs.ENV, str(directory))
    monkeypatch.setenv(obs.ID_ENV, identity)
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")
    source = checkpoint(tmp_path, "parent", b"initial")
    value = worker(source)
    configured.update(max_steps=2, parent_directory=str(source))
    calls = {index: {"dense": 1, "varlen": 3, "tokens": 5} for index in range(36)}

    def actual_state(physical):
        observed = obs.worker_state(value)
        state = copy.deepcopy(native_template)
        load = {**physical, "pid": os.getpid(), "weight_receipt": observed["receipt"]}
        state["process"].update(pid=os.getpid(), load=load)
        state["process"]["blas"].update(pid=os.getpid(), load=load)
        state["attention"].update(
            layers=36, model_config={"num_hidden_layers": 36, "id2label": {i: str(i) for i in range(36)}}
        )
        state["attention"]["linear_controls"]["checked_projection_modules"] = 36 * 7
        return json_value(state)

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
                self.native = actual_state(self.physical)
                emit_native("native_bf16_sampler_loaded", state=self.native)
                return [self.native]
            if method == "request_consistent_update_weights":
                emit_native("native_bf16_sampler_generation_closed", state=self.native, calls=calls)
                self.physical = reload_worker(value, *args)
                self.native = actual_state(self.physical)
                emit_native("native_bf16_sampler_loaded", state=self.native)
                return [self.physical]
            if method == "rl_observation_state":
                return [copy.deepcopy(obs.worker_state(value))]
            if method == "native_bf16_state":
                return [copy.deepcopy(self.native)]
            assert method == "native_bf16_close"
            receipt = emit_native("native_bf16_sampler_closed", state=self.native, calls=calls)
            return [
                {
                    "state": self.native,
                    "receipt": receipt,
                    "owner": args[0],
                    "generation": args[1],
                    "rank": 0,
                    "pid": os.getpid(),
                }
            ]

    trainer = copy.deepcopy(trainer_template)
    trainer["state"].update(pid=os.getpid())
    trainer["state"]["load"].update(pid=os.getpid(), parent=obs.checkpoint_manifest(source), observation_id=identity)
    trainer["state"]["blas"].update(pid=os.getpid(), load=copy.deepcopy(trainer["state"]["load"]))
    emit_native("native_bf16_trainer_loaded", **trainer)

    async def run():
        engine = Engine()
        port = VllmReloadPort(engine, owner, native_bf16=options)
        await port.initialize()
        gate = RequestConsistency(port, 2, on_close=port.record_native_bf16_close, on_poison=port.record_poison)
        for generation in (0, 1):
            s = sample()
            s.token_ids[-1] += generation
            async with gate.request() as lease:
                consistency = dict(
                    weight_update_consistency="request_drain",
                    consistency_generation=generation,
                    consistency_engine_id=owner,
                )
                ordinary = await obs.request_started(
                    engine,
                    NS(stream=False, features=None, token_ids=s.token_ids[:2], cache_salt="1"),
                    "request-" + str(generation),
                    consistency=consistency,
                )
                native = await native_request_started(engine, ordinary, options)
                lease.mark_submitted()
                output = NS(
                    outputs=[NS(token_ids=s.token_ids[2:], logprobs=[{s.token_ids[2]: NS(logprob=s.logprobs[2])}])]
                )
                lease.mark_terminal()
                await obs.request_completed(engine, ordinary, output)
                await native_request_completed(engine, native)
            step = generation + 1
            record_batch(step, [s])
            for event in ("forward_start", "forward_end", "optimizer_start", "optimizer_complete"):
                emit_native(
                    "native_bf16_trainer_" + event,
                    **{**trainer, "step": step, "micro_step": 0 if event.startswith("forward") else None},
                )
            obs.emit("prepared_trainer_optimizer_step", rank=0, step=step)
            if generation == 0:
                target = tmp_path / "run/broadcasts/step_1"
                target.mkdir(parents=True)
                save_file(
                    {name: parameter.detach() + 1 for name, parameter in value.model_runner.model.named_parameters()},
                    target / "model.safetensors",
                )
                obs.observe_broadcast(target, "run", 1, "test-run")
                await gate.reload(
                    ReloadRequest("reload-1", str(target), obs.checkpoint_manifest(target)["content_sha256"], 1, 0)
                )
        obs.emit("prepared_trainer_final_export", rank=0, step=2)
        emit_native("native_bf16_trainer_closed", **{**trainer, "step": 2})
        close_id = str(uuid.uuid4())
        closed = await gate.close(close_id, 1)
        pid = os.getpid()
        with monkeypatch.context() as other_process:
            other_process.setattr(obs.os, "getpid", lambda: pid + 1)
            obs.emit(
                "request_consistency_close_acknowledged",
                engine_id=owner,
                close_id=close_id,
                generation=1,
                closure_receipt=closed["closure_receipt"],
            )

    asyncio.run(run())
    read = obs.read_journals(directory)
    assert obs.verify(directory, identity)["samples_from_observed_trainer_reload"] == 1
    result = join_native_completion(read, configured)
    assert result["requested_generations"] == [0, 1] and result["qualification"] == "unassessed"
    assert all("native_bf16" not in row["payload"]["workers"][0] for row in read if row["event"] == "request_started")
    closed = next(row for row in read if row["event"] == "native_bf16_sampler_closed")
    assert set(closed["payload"]["calls"]) == set(map(str, range(36)))
    ordinary_rows = [row for row in read if not row["event"].startswith("native_bf16_")]
    for row in ordinary_rows:
        if row["event"] in ("request_consistency_initialized", "request_consistent_reload_completed"):
            row["payload"]["observed_workers"][0]["unknown_field"] = "rejected"
    with pytest.raises(ValueError, match="matching observed worker load"):
        obs.verify_consistency_chain(ordinary_rows)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_forward",
        "missing_optimizer",
        "missing_close",
        "wrong_generation",
        "wrong_owner",
        "missing_initial_cache_reset",
        "missing_post_reload_request",
        "wrong_profile",
        "empty_functions",
        "zero_calls",
        "negative_calls",
        "nan_calls",
        "missing_native_request",
        "wrong_physical_binding",
        "wrong_optimizer_order",
        "wrong_terminal_generation",
        "wrong_model_layers",
    ],
)
def test_native_completion_rejects_incomplete_or_drifting_receipts(completion, mutation):
    rows, configured = completion
    if mutation.startswith("missing_") and mutation in {"missing_forward", "missing_optimizer", "missing_close"}:
        suffix = {
            "missing_forward": "trainer_forward_end",
            "missing_optimizer": "trainer_optimizer_complete",
            "missing_close": "sampler_closed",
        }[mutation]
        rows[:] = [row for row in rows if row["event"] != "native_bf16_" + suffix]
    elif mutation == "missing_initial_cache_reset":
        next(row for row in rows if row["event"] == "request_consistency_initialized")["payload"][
            "native_bf16_initial_cache_reset"
        ] = False
    elif mutation == "missing_post_reload_request":
        rows[:] = [
            row
            for row in rows
            if not (
                row["event"].startswith("request_")
                and "workers" in row["payload"]
                and row["payload"]["workers"][0]["generation"] == 1
            )
        ]
    elif mutation == "empty_functions":
        for row in rows:
            if row["event"].startswith("native_bf16_trainer_"):
                row["payload"]["functions"] = {}
    elif mutation.endswith("_calls"):
        value = {"zero_calls": 0, "negative_calls": -1, "nan_calls": float("nan")}[mutation]
        next(row for row in rows if row["event"] == "native_bf16_sampler_closed")["payload"]["calls"]["0"] = dict(
            dense=value, varlen=value, tokens=value
        )
    elif mutation == "missing_native_request":
        rows[:] = [row for row in rows if row["event"] != "native_bf16_request_started"]
    elif mutation == "wrong_physical_binding":
        next(row for row in rows if row["event"] == "request_consistent_reload_completed")["payload"][
            "observed_workers"
        ][0]["receipt"] = "different"
    elif mutation == "wrong_optimizer_order":
        next(row for row in rows if row["event"] == "prepared_trainer_optimizer_step")["sequence"] = 0
    elif mutation == "wrong_terminal_generation":
        next(row for row in rows if row["event"] == "request_consistency_closed")["payload"]["generation"] = 99
    elif mutation == "wrong_model_layers":
        next(row for row in rows if row["event"] == "native_bf16_sampler_loaded")["payload"]["state"]["attention"][
            "model_config"
        ]["num_hidden_layers"] = 99
    else:
        state = next(row for row in rows if row["event"] == "native_bf16_sampler_loaded")["payload"]["state"]["process"]
        if mutation == "wrong_profile":
            state["runtime"]["hip"] = "drift"
        else:
            state["load"]["owner" if mutation == "wrong_owner" else "generation"] = "wrong"
    with pytest.raises((ValueError, KeyError)):
        join_native_completion(rows, configured)


@pytest.mark.parametrize("fault", [None, "missing_replica", "bad_provider", "orphan_worker"])
def test_native_bf16_completion_checks_each_policy_replica(recipe, fault):
    rows, configured = completion_rows(recipe)
    common = [row for row in rows if row["event"].startswith(("native_bf16_trainer_", "prepared_trainer_"))]
    sampler = [row for row in rows if row not in common]

    def replica(index):
        def rewrite(value):
            if isinstance(value, dict):
                return {key: rewrite(item) for key, item in value.items()}
            if isinstance(value, list):
                return [rewrite(item) for item in value]
            if isinstance(value, str):
                if value == "engine":
                    return f"engine-{index}"
                if value == "cpu-fixture":
                    return f"replica-{index}"
                if value in {row["receipt"] for row in sampler} or value.startswith("weights"):
                    return f"r{index}-{value}"
            return value

        selected = rewrite(sampler)
        selected.append(
            {
                "host": f"replica-{index}",
                "pid": 22,
                "receipt": f"r{index}-weights0",
                "event": "worker_initial_state",
                "payload": {},
            }
        )
        return selected

    replicas = [replica(0), replica(1)]
    if fault == "missing_replica":
        replicas.pop()
    if fault == "bad_provider":
        replicas[1][0]["payload"]["state"]["attention"]["provider"]["compiled_provider"]["sha256"] = "f" * 64
    if fault == "orphan_worker":
        replicas[1][-1]["pid"] = 999
    if fault:
        with pytest.raises((ValueError, KeyError)):
            join_native_completion(common + sum(replicas, []), {**configured, "policy_replicas": 2})
    else:
        result = join_native_completion(common + sum(replicas, []), {**configured, "policy_replicas": 2})
        assert set(result["replicas"]) == {"engine-0", "engine-1"}
        assert all(item["requested_generations"] == [0, 1] for item in result["replicas"].values())
