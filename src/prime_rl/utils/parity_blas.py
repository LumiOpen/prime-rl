"""Explicit process-lifetime BLAS preference for the shared-FA2 parity diagnostic."""

import copy
import os

import torch

from prime_rl.utils.parity_capture import digest, require

OPTION = "diagnostic_blas_preference"
LINEAR_OPTION = "diagnostic_sampler_linear"
SKINNY_ENV = "VLLM_ROCM_USE_SKINNY_GEMM"
ROCM_LINEAR_UTILS_SHA256 = "8d732d33cbc9ebcf18eba9ec3ef3ecedd46d0fc1405beff97d2854fadb7532fd"
LINEAR_APPLY_SHA256 = "10b1ebae493158ca1074aef37a9f466f4e8e536c5a71d91c5b66062095ce3a44"
AITER_SHA256 = "1a9b53f4a6c5152ae6121889b2b734e7c7cd515ac4095b32aa53db6528b0dc45"
HEAD_APPLY_SHA256 = "60b116e260d5438513c9bb60370306eed5e9b0ce612bfbe0a3885e64fdf0587b"


def validate_option(value):
    require(value is None or value == "cublas", "Diagnostic BLAS preference must be absent or cublas")
    return value


def requested_preference(plan):
    requested = validate_option(plan.get(OPTION))
    if requested is None:
        require(plan.get(LINEAR_OPTION) is None, "Sampler linear diagnostic requires the matched BLAS option")
        require(
            all(
                plan.get("runtime", {}).get(role, {}).get("effective_config", {}).get(OPTION) is None
                for role in ("trainer", "sampler")
            ),
            "Diagnostic BLAS preference must match both native roles",
        )
        return None
    require(
        all(plan["runtime"][role]["effective_config"].get(OPTION) == requested for role in ("trainer", "sampler")),
        "Diagnostic BLAS preference must match both native roles",
    )
    inference = plan["runtime"]["sampler"]["effective_config"]["native_inference_config"]
    require(inference.get("shared_fa2_diagnostic") is not None, "Diagnostic BLAS preference requires shared FA2")
    require(
        plan.get(LINEAR_OPTION) == plan["runtime"]["sampler"]["effective_config"].get(LINEAR_OPTION) == "torch",
        "Matched BLAS diagnostic requires an explicit sampler torch-linear intervention",
    )
    return requested


def runtime_controls():
    names = {"TORCH_BLAS_PREFER_HIPBLASLT", "PYTORCH_TUNABLEOP_ENABLED", SKINNY_ENV, "VLLM_BATCH_INVARIANT"}
    names.update(name for name in os.environ if name.startswith(("PYTORCH_TUNABLEOP_", "VLLM_ROCM_USE_AITER")))
    return {
        "tunableop_enabled": torch.cuda.tunable.is_enabled(),
        "environment": {name: os.environ.get(name) for name in sorted(names)},
    }


def diagnostic_environment(plan, role, environment):
    result = environment.copy()
    if requested_preference(plan) is not None and role == "sampler":
        inherited = plan["runtime"]["sampler"]["effective_config"]["diagnostic_linear_environment"]
        require(result.get(SKINNY_ENV) == inherited["before"], "Inherited sampler skinny environment changed")
        result[SKINNY_ENV] = inherited["selected"]
        require(result[SKINNY_ENV] == "0", "Sampler skinny override differs")
    return result


class ProcessBlasPreference:
    def __init__(self, *, role, rank, preference=None):
        require(role in ("trainer", "sampler") and type(rank) is int and rank >= 0, "Invalid BLAS process owner")
        self.role, self.rank, self.pid = role, rank, os.getpid()
        self.preference = preference or torch.backends.cuda.preferred_blas_library
        self.controls = runtime_controls()
        require(self.controls["tunableop_enabled"] is False, "Diagnostic BLAS requires TunableOp disabled")
        before = self.preference()
        require(
            before == torch._C._BlasBackend.Cublaslt,
            "Diagnostic BLAS activation requires the observed Cublaslt baseline",
        )
        self.before = str(before)
        self.preference("cublas")
        require(self.preference() == torch._C._BlasBackend.Cublas, "Diagnostic BLAS preference did not activate")

    def observe(self, load):
        from prime_rl.utils.attention_observer import source_pin

        require(os.getpid() == self.pid, "Diagnostic BLAS owner process changed")
        return {
            "role": self.role,
            "rank": self.rank,
            "pid": self.pid,
            "load": copy.deepcopy(load),
            "requested": "cublas",
            "before_activation": self.before,
            "actual": str(self.preference()),
            "controls_at_activation": copy.deepcopy(self.controls),
            "controls": runtime_controls(),
            "source": source_pin(ProcessBlasPreference),
            "scope": "Owned diagnostic process, including trainer backward and zero-LR optimizer; no restoration claim.",
        }


def validate_state(state, *, role, rank, load):
    from prime_rl.utils.attention_observer import source_pin

    require(
        state["role"] == role
        and state["rank"] == rank
        and type(state["pid"]) is int
        and state["pid"] > 0
        and state["load"] == load
        and state["requested"] == "cublas"
        and state["before_activation"] == str(torch._C._BlasBackend.Cublaslt)
        and state["actual"] == str(torch._C._BlasBackend.Cublas)
        and state["source"] == source_pin(ProcessBlasPreference),
        "Diagnostic BLAS preference, source or load owner changed",
    )
    require(
        state["controls"]["tunableop_enabled"] is False
        and state["controls_at_activation"]["tunableop_enabled"] is False
        and state["controls"] == state["controls_at_activation"],
        "Diagnostic TunableOp or linear environment changed",
    )
    require(state["pid"] == load["pid"], "Diagnostic BLAS PID differs from its load")


def observe_trainer(journal, event, *, activate=False):
    if journal is None or requested_preference(journal.plan) is None:
        return
    rank = int(journal.engine.removeprefix("trainer-"))
    require(
        torch.distributed.is_initialized() and torch.distributed.get_rank() == rank and journal.pid == os.getpid(),
        "Diagnostic trainer BLAS rank/PID differs from its native journal/process group",
    )
    if activate:
        require(not hasattr(journal, "_blas_preference"), "Diagnostic trainer BLAS preference already active")
        journal._blas_preference = ProcessBlasPreference(role="trainer", rank=rank)
    require(hasattr(journal, "_blas_preference"), "Diagnostic trainer BLAS preference not activated before " + event)
    session = journal._blas_preference
    load = {
        "plan": digest(journal.plan),
        "phase": journal.phase,
        "checkpoint": journal.ack["payload"]["checkpoint"],
        "loaded_receipt": journal.ack["receipt"],
        "engine": journal.engine,
        "rank": rank,
        "pid": journal.pid,
    }
    state = session.observe(load)
    journal.emit(
        "blas_preference_" + event,
        {"state": state, "forward_start_receipt": journal.active["receipt"] if journal.active else None},
    )
    validate_state(state, role="trainer", rank=rank, load=load)


def sampler_linear_controls(model):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from prime_rl.utils.attention_observer import source_pin
    from prime_rl.utils.linear_operand_probe import native_terminal_context

    count = 0
    for layer in model.model.layers:
        for module in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.self_attn.o_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        ):
            method = module.quant_method
            require(
                type(method) is UnquantizedLinearMethod
                and getattr(method.apply, "__func__", None) is UnquantizedLinearMethod.apply
                and getattr(module, "bias", None) is None,
                "Diagnostic sampler linear apply/bias differs",
            )
            count += 1
    return {
        "selectors": native_terminal_context()[1],
        "aiter_enabled": rocm_aiter_ops.is_enabled(),
        "aiter_linear_enabled": rocm_aiter_ops.is_linear_enabled(),
        "aiter_source": source_pin(rocm_aiter_ops),
        "checked_projection_modules": count,
        "q_apply": source_pin(model.model.layers[0].self_attn.q_proj.quant_method.apply),
        "head_apply": source_pin(model.lm_head.quant_method.apply),
        "head_logits": source_pin(model.logits_processor._get_logits),
        "head_fp32_enabled": getattr(model.logits_processor, "_fp32_lm_head_enabled", False),
        "scope": "Combined BLAS preference and explicit sampler skinny-disable; pinned dispatch excludes AITER. No HIP kernel identity or BLAS-only causal claim.",
    }


def validate_sampler_linear_controls(state):
    selectors = state["selectors"]
    require(
        selectors["skinny_enabled"] is False
        and selectors["batch_invariant"] is False
        and all(
            value is False or value is None
            for value in (
                selectors["tgemm_enabled"],
                selectors["triton_gemm_enabled"],
                state["aiter_enabled"],
                state["aiter_linear_enabled"],
            )
        ),
        "Diagnostic sampler skinny/AITER bypass is active",
    )
    require(
        selectors["dispatch"]["qualname"] == "rocm_unquantized_gemm"
        and selectors["implementation"]["qualname"] == "rocm_unquantized_gemm_impl"
        and selectors["dispatch"]["source_sha256"]
        == selectors["implementation"]["source_sha256"]
        == ROCM_LINEAR_UTILS_SHA256
        and state["q_apply"]["qualname"] == "UnquantizedLinearMethod.apply"
        and state["q_apply"]["source_sha256"] == LINEAR_APPLY_SHA256
        and state["aiter_source"]["source_sha256"] == AITER_SHA256
        and state["head_apply"]["qualname"] == "UnquantizedEmbeddingMethod.apply"
        and state["head_apply"]["source_sha256"] == HEAD_APPLY_SHA256
        and state["checked_projection_modules"] > 0
        and state["head_fp32_enabled"] is True
        and state["head_logits"]["module"] == "prime_rl.inference.patches"
        and state["head_logits"]["qualname"] == "monkey_patch_fp32_lm_head.<locals>._patched_get_logits",
        "Diagnostic sampler linear/head dispatch source differs",
    )
