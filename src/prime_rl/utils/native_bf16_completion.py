"""Join pinned native control receipts with ordinary prepared-run completion."""

from prime_rl.inference.shared_fa2 import SharedFA2Attention
from prime_rl.utils.attention_observer import require, source_pin
from prime_rl.utils.native_bf16 import NativeBF16Process, validate_profile, validate_sampler_bindings
from prime_rl.utils.parity_blas import validate_sampler_linear_controls, validate_state
from prime_rl.utils.rl_observation import digest


def validate_process(state, options, role, rank, pid):
    require(
        state["recipe"] == options
        and state["recipe_sha256"] == digest(options)
        and state["role"] == role
        and state["rank"] == rank
        and state["pid"] == pid
        and state["load"]["pid"] == pid
        and state["load"]["rank"] == rank
        and state["source"] == source_pin(NativeBF16Process),
        "Native BF16 process recipe/source/owner differs",
    )
    validate_profile(options, role, state["runtime"])
    validate_state(state["blas"], role=role, rank=rank, load=state["load"])
    if role == "sampler":
        require(state["linear_environment"]["selected"] == "0", "Native BF16 skinny selection is missing")


def validate_provider(provider, options):
    require(
        provider["compiled_provider"]["sha256"] == options["provider_sha256"]
        and provider["interface"]["sha256"] == options["interface_sha256"]
        and provider["use_triton_rocm"] is False,
        "Native BF16 provider differs",
    )


def validate_functions(functions, options):
    require(set(functions) == {"dense", "varlen"}, "Native BF16 FA2 function roster differs")
    for kind, name in (("dense", "flash_attn_func"), ("varlen", "flash_attn_varlen_func")):
        require(
            functions[kind]
            == {
                "module": "flash_attn.flash_attn_interface",
                "qualname": name,
                "source_sha256": options["interface_sha256"],
            },
            "Native BF16 actual FA2 function source differs",
        )


def join_native_completion(rows, configured):
    from prime_rl.utils.checkpoint_recovery import first_step
    from prime_rl.utils.recovery_plan import digest

    options = configured.get("native_bf16")
    if options is None:
        require(not any(row["event"].startswith("native_bf16_") for row in rows), "Unauthored native BF16 receipts")
        return None
    if configured.get("policy_replicas", 1) > 1:
        from prime_rl.utils.rl_observation import consistency_partitions

        groups = consistency_partitions(rows)
        require(len(groups) == configured["policy_replicas"], "Native BF16 policy replica roster differs")
        common = [row for row in rows if row["event"].startswith(("native_bf16_trainer_", "prepared_trainer_"))]
        first_engine, first_group = next(iter(groups.items()))
        first = join_native_completion(common + first_group, {**configured, "policy_replicas": 1})
        replicas = {first_engine: first}
        for engine, group in list(groups.items())[1:]:
            replicas[engine] = join_sampler_completion(group, configured, first["trainer_receipts"])
        return {"qualification": "unassessed", "replicas": replicas}
    steps, ranks = configured["max_steps"], configured["trainer_ranks"]
    start = first_step(configured)
    trainer = [row for row in rows if row["event"].startswith("native_bf16_trainer_")]
    require({row["payload"]["rank"] for row in trainer} == set(ranks), "Native BF16 trainer ranks are incomplete")
    trainer_receipts, owners = [], set()
    for rank in ranks:
        events = sorted((row for row in trainer if row["payload"]["rank"] == rank), key=lambda row: row["sequence"])
        identities = {(row["host"], row["pid"]) for row in events}
        require(
            len(identities) == 1 and not owners.intersection(identities), "Native BF16 trainer PID ownership differs"
        )
        owners.update(identities)
        first = events[0]["payload"]
        require(
            events[0]["event"] == "native_bf16_trainer_loaded" and first["step"] == start - 1,
            "Native BF16 trainer was not installed before work",
        )
        load = first["state"]["load"]
        require(
            load["kind"] == ("native_trainer_initial_parent" if start == 1 else "native_trainer_restored_checkpoint")
            and load["parent"]["directory"] == configured["parent_directory"]
            and load["observation_id"] == events[0]["observation_id"],
            "Native BF16 trainer initial parent differs",
        )
        if start > 1:
            from prime_rl.utils.recovery_plan import trainer_receipt

            document = configured["recovery"]
            saved = trainer_receipt(document["restore"], rank)
            require(
                load["checkpoint_step"] == start - 1
                and load["recovery_sha256"] == digest(document)
                and load["source_receipt"] == saved["receipt"]
                and load["evidence"] == saved["payload"]["evidence"],
                "Native BF16 restored checkpoint identity differs",
            )
        for row in events:
            payload = row["payload"]
            require(
                payload["world_size"] == len(ranks)
                and payload["state"] == first["state"]
                and payload["functions"] == first["functions"]
                and payload["provider"] == first["provider"],
                "Native BF16 trainer controls changed",
            )
            validate_process(payload["state"], options, "trainer", rank, row["pid"])
            validate_provider(payload["provider"], options)
            validate_functions(payload["functions"], options)
        index = 1
        for step in range(start, steps + 1):
            micro = 0
            while index < len(events) and events[index]["event"] == "native_bf16_trainer_forward_start":
                pair = events[index : index + 2]
                require(
                    len(pair) == 2
                    and [row["event"] for row in pair]
                    == ["native_bf16_trainer_forward_start", "native_bf16_trainer_forward_end"]
                    and all(row["payload"]["step"] == step and row["payload"]["micro_step"] == micro for row in pair),
                    "Native BF16 forward receipts are unpaired or reordered",
                )
                index += 2
                micro += 1
            pair = events[index : index + 2]
            require(
                micro > 0
                and len(pair) == 2
                and [row["event"] for row in pair]
                == ["native_bf16_trainer_optimizer_start", "native_bf16_trainer_optimizer_complete"]
                and all(row["payload"]["step"] == step for row in pair),
                "Native BF16 optimizer receipts are incomplete",
            )
            prepared = [
                row
                for row in rows
                if row["event"] == "prepared_trainer_optimizer_step"
                and row["payload"]["rank"] == rank
                and row["payload"]["step"] == step
            ]
            require(
                index + 2 < len(events)
                and len(prepared) == 1
                and (prepared[0]["host"], prepared[0]["pid"]) in identities
                and pair[-1]["sequence"] < prepared[0]["sequence"] < events[index + 2]["sequence"],
                "Native BF16 optimizer completion differs from the prepared trainer event",
            )
            index += 2
        require(
            index == len(events) - 1
            and events[-1]["event"] == "native_bf16_trainer_closed"
            and events[-1]["payload"]["step"] == steps,
            "Native BF16 trainer closure is missing",
        )
        exports = [
            row for row in rows if row["event"] == "prepared_trainer_final_export" and row["payload"]["rank"] == rank
        ]
        require(
            len(exports) == 1
            and (exports[0]["host"], exports[0]["pid"]) in identities
            and exports[0]["sequence"] < events[-1]["sequence"],
            "Native BF16 trainer closed before its final export",
        )
        trainer_receipts.extend(row["receipt"] for row in events)

    return join_sampler_completion(rows, configured, trainer_receipts)


def join_sampler_completion(rows, configured, trainer_receipts):
    """Join one physical sampler lifetime without repeating the shared trainer audit."""
    from prime_rl.utils.checkpoint_recovery import first_step

    options = configured["native_bf16"]
    sampler = sorted(
        (row for row in rows if row["event"].startswith("native_bf16_sampler_")), key=lambda row: row["sequence"]
    )
    require(len({(row["host"], row["pid"]) for row in sampler}) == 1, "Native BF16 sampler owner is not unique")
    loads, closed, counters, owner = {}, [], {}, None
    for row in sampler:
        payload, event = row["payload"], row["event"]
        require(
            event
            in {"native_bf16_sampler_loaded", "native_bf16_sampler_generation_closed", "native_bf16_sampler_closed"},
            "Native BF16 sampler failed or emitted an unknown event",
        )
        state = payload["state"]
        process, attention = state["process"], state["attention"]
        validate_process(process, options, "sampler", 0, row["pid"])
        validate_provider(attention["provider"], options)
        validate_functions({key: attention[key] for key in ("dense", "varlen")}, options)
        validate_sampler_linear_controls(attention["linear_controls"])
        require(
            attention["adapter"] == source_pin(SharedFA2Attention)
            and attention["layers"] == attention["model_config"]["num_hidden_layers"]
            and attention["linear_controls"]["checked_projection_modules"] == attention["layers"] * 7,
            "Native BF16 attention source or projection coverage differs",
        )
        load = process["load"]
        generation = load["generation"]
        owner = owner or load["owner"]
        require(load["owner"] == owner and load["complete"] is True, "Native BF16 sampler load owner differs")
        if event == "native_bf16_sampler_loaded":
            require(
                generation == len(loads) == len(closed), "Native BF16 sampler generations are incomplete or reordered"
            )
            loads[generation] = state
        else:
            require(
                generation == len(closed) and loads.get(generation) == state,
                "Native BF16 closes a different generation",
            )
            require(
                type(attention["layers"]) is int
                and attention["layers"] > 0
                and set(payload["calls"]) == {str(index) for index in range(attention["layers"])},
                "Native BF16 close omits layer counters",
            )
            require(
                all(
                    set(call) == {"dense", "varlen", "tokens"}
                    and all(type(value) is int and value >= 0 for value in call.values())
                    for call in payload["calls"].values()
                ),
                "Native BF16 close has invalid layer counters",
            )
            counters[generation] = payload["calls"]
            closed.append(row["receipt"])
    require(
        len(loads) >= 2 and len(loads) == len(closed) and sampler[-1]["event"] == "native_bf16_sampler_closed",
        "Native BF16 requires a reloaded sampler and terminal adapter closure",
    )
    require(
        [row["event"] for row in sampler]
        == ["native_bf16_sampler_loaded", "native_bf16_sampler_generation_closed"] * (len(loads) - 1)
        + ["native_bf16_sampler_loaded", "native_bf16_sampler_closed"],
        "Native BF16 terminal adapter closure must occur exactly once after all generations",
    )
    initial = [row for row in rows if row["event"] == "request_consistency_initialized"]
    terminal = [row for row in rows if row["event"] == "request_consistency_closed"]
    require(
        len(initial) == len(terminal) == 1
        and initial[0]["payload"].get("native_bf16") == [loads[0]]
        and initial[0]["payload"].get("native_bf16_initial_cache_reset") is True
        and initial[0]["payload"]["engine_id"] == terminal[0]["payload"]["engine_id"] == owner,
        "Native BF16 API initialization/closure differs",
    )
    closing = terminal[0]["payload"]["native_bf16"]
    require(
        len(closing) == 1
        and closing[0]["receipt"] == closed[-1]
        and closing[0]["state"] == loads[len(loads) - 1]
        and terminal[0]["payload"]["generation"] == len(loads) - 1,
        "Native BF16 terminal closure receipt differs",
    )
    reloads = sorted(
        (row for row in rows if row["event"] == "request_consistent_reload_completed"),
        key=lambda row: row["payload"]["generation"],
    )
    phases = [initial[0], *reloads]
    require(len(phases) == len(loads), "Native BF16 generations differ from the physical reload chain")
    for generation, row in enumerate(phases):
        payload = row["payload"]
        require(
            payload["native_bf16"] == [loads[generation]] and payload["engine_id"] == owner,
            "Native BF16 API load controls differ from the installed generation",
        )
        validate_sampler_bindings(
            payload["native_bf16"], payload["observed_workers"], recipe=options, owner=owner, generation=generation
        )
        physical = payload["workers"]
        require(
            len(physical) == 1
            and all(loads[generation]["process"]["load"][key] == value for key, value in physical[0].items()),
            "Native BF16 load differs from the acknowledged physical state",
        )
    native_starts = [row for row in rows if row["event"] == "native_bf16_request_started"]
    native_ends = [row for row in rows if row["event"] == "native_bf16_request_completed"]
    starts = {row["receipt"]: row for row in rows if row["event"] == "request_started"}
    ends = {row["payload"]["start_receipt"]: row for row in rows if row["event"] == "request_completed"}
    require(
        len(native_starts) == len(native_ends) == len(starts) == len(ends)
        and {row["payload"]["ordinary_start_receipt"] for row in native_starts} == starts.keys(),
        "Native BF16 request control coverage is incomplete",
    )
    requested = set()
    for native in native_starts:
        payload = native["payload"]
        ordinary = starts[payload["ordinary_start_receipt"]]
        finished = ends[ordinary["receipt"]]
        matched = [row for row in native_ends if row["payload"]["native_start_receipt"] == native["receipt"]]
        require(
            len(matched) == 1
            and {key: value for key, value in matched[0]["payload"].items() if key != "native_start_receipt"}
            == payload,
            "Native BF16 request controls changed or lack a matching completion",
        )
        require(
            all(
                (row["host"], row["pid"]) == (ordinary["host"], ordinary["pid"])
                for row in (native, matched[0], finished)
            )
            and ordinary["sequence"] < native["sequence"] < finished["sequence"] < matched[0]["sequence"],
            "Native BF16 request control events do not bracket the ordinary request",
        )
        generation = ordinary["payload"]["consistency_generation"]
        boundary = phases[generation + 1] if generation + 1 < len(phases) else terminal[0]
        require(
            matched[0]["sequence"] < boundary["sequence"],
            "Native BF16 request completion crosses reload or terminal closure",
        )
        require(
            payload["request_id"] == ordinary["payload"]["request_id"] and payload["states"] == [loads[generation]],
            "Native BF16 request uses a different installed generation",
        )
        validate_sampler_bindings(
            payload["states"], ordinary["payload"]["workers"], recipe=options, owner=owner, generation=generation
        )
        if finished["payload"]["samples"]:
            requested.add(generation)
    if any(phase["payload"].get("request", {}).get("transport") == "nccl" for phase in phases):
        from prime_rl.utils.nccl_observation import NCCLReloadRequest, load_transfer

        descriptors = {
            generation: load_transfer(
                phase["payload"]["request"]["transfer_dir"],
                NCCLReloadRequest(**phase["payload"]["request"]),
                observation_id=phase["observation_id"],
            )["descriptor"]
            for generation, phase in enumerate(phases)
            if generation > 0
        }
        require(
            1 in requested
            and requested <= descriptors.keys()
            and descriptors[1]["update_kind"] == "startup"
            and descriptors[1]["step"] == first_step(configured) - 1
            and descriptors[1]["optimizer_steps_completed"] == 0
            and any(
                descriptors[generation]["update_kind"] == "optimizer_update"
                and descriptors[generation]["optimizer_steps_completed"] > 0
                for generation in requested
            ),
            "Native BF16 NCCL lacks startup and trained-transfer real requests",
        )
    else:
        require(
            0 in requested and any(generation > 0 for generation in requested),
            "Native BF16 lacks initial and post-reload real requests",
        )
    require(
        all(
            all(call["tokens"] > 0 and call["dense"] + call["varlen"] > 0 for call in counters[generation].values())
            for generation in requested
        ),
        "Native BF16 sampled generations lack positive all-layer attention coverage",
    )
    return {
        "qualification": "unassessed",
        "trainer_receipts": trainer_receipts,
        "sampler_receipts": [row["receipt"] for row in sampler],
        "requested_generations": sorted(requested),
    }
