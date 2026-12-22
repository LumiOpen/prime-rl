"""Explicit native BF16 runtime ownership and receipts, independent of parity plans."""

import copy
import json
import os

import torch

from prime_rl.configs.shared import NativeBF16Config
from prime_rl.utils.attention_observer import require, runtime_pin, source_pin
from prime_rl.utils.nccl_observation import weight_source
from prime_rl.utils.parity_blas import ProcessBlasPreference
from prime_rl.utils.parity_blas import validate_state as validate_blas
from prime_rl.utils.rl_observation import checkpoint_manifest, digest, emit, require_request_consistency_observation


def json_value(value):
    """Normalize JSON keys before hashing, including layer counters and HF id2label."""
    return json.loads(json.dumps(value, allow_nan=False))


def emit_native(event, **payload):
    return emit(event, _durable=True, **json_value(payload))


def validate_sampler_bindings(states, observed, *, recipe, owner, generation):
    require(isinstance(states, list) and len(states) == len(observed) == 1, "Native BF16 sampler roster differs")
    state, worker = states[0]["process"], observed[0]
    load = state["load"]
    require(
        state["recipe"] == recipe
        and state["recipe_sha256"] == digest(recipe)
        and state["role"] == "sampler"
        and state["rank"] == load["rank"] == worker["rank"] == 0
        and state["pid"] == load["pid"] == worker["pid"]
        and load["owner"] == owner
        and load["generation"] == worker["generation"] == generation
        and load["complete"] is True
        and load["weight_receipt"] == worker["receipt"]
        and weight_source(load) == weight_source(worker, observed=True),
        "Native BF16 controls do not bind the ordinary worker load",
    )


async def native_request_started(engine, ordinary, options):
    require_request_consistency_observation()
    require(
        ordinary is not None and ordinary["weight_update_consistency"] == "request_drain",
        "Native BF16 request lacks an ordinary observed lease",
    )
    states = await engine.collective_rpc("native_bf16_state")
    validate_sampler_bindings(
        states,
        ordinary["workers"],
        recipe=options,
        owner=ordinary["consistency_engine_id"],
        generation=ordinary["consistency_generation"],
    )
    payload = {"ordinary_start_receipt": ordinary["receipt"], "request_id": ordinary["request_id"], "states": states}
    receipt = emit_native("native_bf16_request_started", **payload)
    return {"receipt": receipt, "payload": payload, "ordinary": ordinary, "options": options}


async def native_request_completed(engine, context):
    states = await engine.collective_rpc("native_bf16_state")
    ordinary = context["ordinary"]
    validate_sampler_bindings(
        states,
        ordinary["workers"],
        recipe=context["options"],
        owner=ordinary["consistency_engine_id"],
        generation=ordinary["consistency_generation"],
    )
    require(states == context["payload"]["states"], "Native BF16 request controls changed inside its lease")
    return emit_native("native_bf16_request_completed", **context["payload"], native_start_receipt=context["receipt"])


def sampler_environment(environment):
    result = dict(environment)
    require("PRIME_RL_PARITY_PLAN" not in result, "native_bf16 cannot share a parity-plan process")
    require("PRIME_RL_NATIVE_BF16_SKINNY_BEFORE" not in result, "native_bf16 sampler environment was already bound")
    result["PRIME_RL_NATIVE_BF16_SKINNY_BEFORE"] = environment.get("VLLM_ROCM_USE_SKINNY_GEMM", "<unset>")
    result["VLLM_ROCM_USE_SKINNY_GEMM"] = "0"
    return result


def validate_profile(options, role, profile):
    require(role in ("trainer", "sampler"), "Unknown native BF16 role")
    require(
        profile["hip"] and str(profile["gcn_arch"]).split(":")[0] in {"gfx90a", "gfx942"},
        "native_bf16 supports pinned ROCm gfx90a or gfx942 profiles only",
    )
    require(
        digest(profile) == options[role + "_runtime_sha256"],
        "native_bf16 actual runtime differs from its explicit role profile",
    )
    require(
        profile["sources"]["flash_attn/flash_attn_interface.py"] == options["interface_sha256"],
        "native_bf16 interface source differs from runtime profile",
    )
    return profile


class GenerationOwner:
    """Own exactly one initial load followed by ordered, complete reload generations."""

    def __init__(self, owner, rank, pid):
        require(
            isinstance(owner, str) and owner and type(rank) is int and rank == 0 and type(pid) is int and pid > 0,
            "Invalid native BF16 owner",
        )
        self.owner, self.rank, self.pid = owner, rank, pid
        self.status, self.load = "new", None

    def activate(self, load):
        require(self.status in ("new", "loading"), "Native BF16 generation cannot activate from " + self.status)
        expected = 0 if self.load is None else self.load["generation"] + 1
        require(
            load["owner"] == self.owner
            and load["rank"] == self.rank
            and load["pid"] == self.pid
            and type(load["generation"]) is int
            and load["generation"] == expected,
            "Native BF16 load owner/generation differs",
        )
        self.load, self.status = copy.deepcopy(load), "active"

    def observe(self, load):
        require(
            self.status == "active" and load == self.load, "Native BF16 load is incomplete, poisoned, closed or changed"
        )

    def begin_reload(self, owner, generation):
        require(
            self.status == "active"
            and owner == self.owner
            and type(generation) is int
            and generation == self.load["generation"],
            "Native BF16 reload predecessor differs",
        )
        self.status = "loading"

    def close(self, owner, generation):
        require(
            self.status in ("active", "closed")
            and owner == self.owner
            and type(generation) is int
            and generation == self.load["generation"],
            "Native BF16 close owner/generation differs",
        )
        self.status = "closed"

    def poison(self):
        self.status = "poisoned"


class NativeBF16Process:
    def __init__(self, options, role, rank):
        from prime_rl.inference.shared_fa2 import compiled_provider_receipt

        self.options = NativeBF16Config.model_validate(options).model_dump()
        require(not os.environ.get("PRIME_RL_PARITY_PLAN"), "native_bf16 cannot share a parity-plan process")
        require_request_consistency_observation()
        self.role, self.rank, self.pid = role, rank, os.getpid()
        self.runtime = validate_profile(self.options, role, runtime_pin())
        self.provider = compiled_provider_receipt(self.options["provider_sha256"], self.options["interface_sha256"])
        self.linear_environment = None
        if role == "sampler":
            require(
                "PRIME_RL_NATIVE_BF16_SKINNY_BEFORE" in os.environ
                and os.environ.get("VLLM_ROCM_USE_SKINNY_GEMM") == "0",
                "Native sampler linear environment was not bound before import",
            )
            self.linear_environment = {"before": os.environ["PRIME_RL_NATIVE_BF16_SKINNY_BEFORE"], "selected": "0"}
        self.blas = ProcessBlasPreference(role=role, rank=rank)

    def verify_provider(self):
        from prime_rl.inference.shared_fa2 import compiled_provider_receipt

        require(
            compiled_provider_receipt(self.options["provider_sha256"], self.options["interface_sha256"])
            == self.provider,
            "Native BF16 compiled provider changed",
        )

    def observe(self, load):
        require(
            os.getpid() == self.pid and load["pid"] == self.pid and load["rank"] == self.rank,
            "Native BF16 process owner changed",
        )
        validate_profile(self.options, self.role, runtime_pin())
        state = self.blas.observe(load)
        validate_blas(state, role=self.role, rank=self.rank, load=load)
        state["scope"] = (
            "Native owning process through backward, recomputation and optimizer work; no restoration claim."
        )
        return {
            "recipe": self.options,
            "recipe_sha256": digest(self.options),
            "runtime": self.runtime,
            "role": self.role,
            "rank": self.rank,
            "pid": self.pid,
            "load": copy.deepcopy(load),
            "blas": state,
            "linear_environment": self.linear_environment,
            "source": source_pin(NativeBF16Process),
        }


class NativeBF16Trainer:
    def __init__(self, config, model, world, *, restored=None):
        from flash_attn import flash_attn_func, flash_attn_varlen_func
        from transformers.modeling_flash_attention_utils import lazy_import_flash_attention

        require(
            torch.distributed.is_initialized() and torch.distributed.get_rank() == world.rank,
            "Native BF16 trainer rank differs from process group",
        )
        require(
            model.config.model_type == "qwen3" and model.config._attn_implementation == "flash_attention_2",
            "native_bf16 requires actual dense HF Qwen3/FA2 trainer",
        )
        functions, _ = lazy_import_flash_attention("flash_attention_2")
        require(functions[:2] == (flash_attn_func, flash_attn_varlen_func), "Native BF16 trainer dispatch differs")
        self.model, self.model_config, self.world = model, copy.deepcopy(model.config.to_dict()), world
        self.process = NativeBF16Process(config.native_bf16.model_dump(), "trainer", world.rank)
        self.provider = self.process.provider
        self.functions = {"dense": source_pin(functions[0]), "varlen": source_pin(functions[1])}
        self.load = {
            "kind": "native_trainer_initial_parent",
            "rank": world.rank,
            "pid": os.getpid(),
            "parent": checkpoint_manifest(config.model.name),
            "observation_id": os.environ["PRIME_RL_OBSERVATION_ID"],
        }
        if restored is not None:
            self.load.update(restored)
        self.closed = False
        self.observe("loaded", step=0 if restored is None else restored["checkpoint_step"])

    def observe(self, event, *, step, micro_step=None):
        require(
            not self.closed
            and torch.distributed.get_rank() == self.world.rank
            and self.model.config.to_dict() == self.model_config,
            "Native BF16 trainer ownership/model configuration changed",
        )
        return emit_native(
            "native_bf16_trainer_" + event,
            rank=self.world.rank,
            world_size=self.world.world_size,
            step=step,
            micro_step=micro_step,
            state=self.process.observe(self.load),
            provider=self.provider,
            functions=self.functions,
        )

    def close(self, step):
        self.process.verify_provider()
        self.observe("closed", step=step)
        self.closed = True


def trainer_runtime(config, model, world, *, restored=None):
    return NativeBF16Trainer(config, model, world, restored=restored) if config.native_bf16 is not None else None


def observe_trainer(runtime, event, *, step, micro_step=None):
    if runtime is not None:
        runtime.observe(event, step=step, micro_step=micro_step)
