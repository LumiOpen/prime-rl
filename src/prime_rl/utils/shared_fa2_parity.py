"""Separate diagnostic receipts bound to immutable native parity loads."""

from prime_rl.utils.parity_capture import digest, require


def diagnostic_options(plan):
    authored = plan.get("runtime", {}).get("sampler", {}).get("effective_config", {}).get("native_inference_config", {})
    return authored.get("shared_fa2_diagnostic")


def trainer_provider(journal, config, model):
    options = diagnostic_options(journal.plan)
    if options is None:
        return
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from transformers.modeling_flash_attention_utils import lazy_import_flash_attention

    from prime_rl.inference.shared_fa2 import compiled_provider_receipt
    from prime_rl.utils.attention_observer import source_pin

    require(
        config.model.impl == "hf"
        and config.model.attn == "flash_attention_2"
        and config.model.compute_dtype == "bfloat16"
        and config.model.compile is None
        and model.config._attn_implementation == "flash_attention_2",
        "Shared FA2 requires the actual eager BF16 HF FA2 trainer",
    )
    provider = compiled_provider_receipt(options["provider_sha256"], options["interface_sha256"])
    functions, _ = lazy_import_flash_attention("flash_attention_2")
    require(
        functions[:2] == (flash_attn_func, flash_attn_varlen_func),
        "Shared FA2 trainer dispatch differs from the pinned compiled provider",
    )
    journal.emit(
        "shared_fa2_trainer_provider",
        {
            "provider": provider,
            "dense": source_pin(functions[0]),
            "varlen": source_pin(functions[1]),
            "loaded_receipt": journal.ack["receipt"],
        },
    )
    from prime_rl.utils.parity_blas import observe_trainer

    observe_trainer(journal, "activated", activate=True)


def validate_state(states, loaded, options, *, blas_preference=None):
    require(len(states) == len(loaded) == 1, "Shared FA2 diagnostic requires one actual worker")
    state, load = states[0], loaded[0]
    receipt = state["receipt"]
    require(
        state["enabled"] is True
        and receipt["load_state_sha256"] == digest(load)
        and all(receipt[key] == load[key] for key in ("rank", "checkpoint", "generation", "phase")),
        "Shared FA2 differs from the immutable acknowledged load",
    )
    provider = receipt["provider"]
    require(
        provider["compiled_provider"]["sha256"] == options["provider_sha256"]
        and provider["interface"]["sha256"] == options["interface_sha256"]
        and provider["use_triton_rocm"] is False,
        "Shared FA2 provider differs from the explicit plan",
    )
    if blas_preference is not None:
        from prime_rl.utils.parity_blas import validate_sampler_linear_controls
        from prime_rl.utils.parity_blas import validate_state as validate_blas

        require(
            blas_preference == "cublas" and "blas_preference" in state, "Missing diagnostic BLAS preference receipt"
        )
        validate_blas(state["blas_preference"], role="sampler", rank=load["rank"], load=load)
        validate_sampler_linear_controls(state["linear_controls"])
        require(state["linear_controls"] == receipt["linear_controls"], "Diagnostic sampler linear controls changed")
    else:
        require("blas_preference" not in state, "Unrequested diagnostic BLAS preference")
    count = receipt["layers"]
    calls = {int(index): row for index, row in state["calls"].items()}
    require(
        type(count) is int and count > 0 and len(state["calls"]) == count and set(calls) == set(range(count)),
        "Shared FA2 layer set differs",
    )
    require(
        all(
            set(row) == {"dense", "varlen", "tokens"}
            and all(type(value) is int and value >= 0 for value in row.values())
            for row in calls.values()
        ),
        "Shared FA2 call counters must be nonnegative integers",
    )
    return state


def validate_progress(before, after, *, phase, prompt_tokens, output_tokens):
    require(before["receipt"] == after["receipt"], "Shared FA2 intervention identity changed during request")
    require(phase in ("fixed", "reloaded", "rollout"), "Shared FA2 phase differs")
    generated = output_tokens - prompt_tokens if phase == "rollout" else 1
    require(generated > 0, "Shared FA2 rollout has no generated tokens")
    expected = {"dense": 1, "varlen": generated - 1, "tokens": prompt_tokens + generated - 1}
    old = {int(index): row for index, row in before["calls"].items()}
    new = {int(index): row for index, row in after["calls"].items()}
    require(set(old) == set(new), "Shared FA2 layer population changed during request")
    deltas = {index: {key: row[key] - old[index][key] for key in row} for index, row in new.items()}
    require(all(row == expected for row in deltas.values()), "Shared FA2 per-layer request coverage differs")
    return {"per_layer": deltas, "decode_exercised": generated > 1}


async def observe(engine, journal, event, *, output_tokens=None):
    options = diagnostic_options(journal.plan)
    if options is None:
        return
    states = await engine.collective_rpc("parity_shared_fa2_state", args=())
    # Persist rejected observations too; validation never rewrites a weight receipt.
    journal.emit(
        "shared_fa2_" + event,
        {"workers": states, "forward_start_receipt": journal.active["receipt"]},
    )
    from prime_rl.utils.parity_blas import requested_preference

    state = validate_state(
        states, journal.ack["payload"]["workers"], options, blas_preference=requested_preference(journal.plan)
    )
    if event == "worker_state_start":
        journal._shared_fa2_start = state
        return
    progress = validate_progress(
        journal._shared_fa2_start,
        state,
        phase=journal.phase,
        prompt_tokens=len(journal.active["payload"]["token_ids"]),
        output_tokens=len(output_tokens),
    )
    journal.emit("shared_fa2_request_coverage", progress)
