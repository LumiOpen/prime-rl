"""Explicit fixed-forward diagnostic; ordinary parity and training stay separate."""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from prime_rl.utils import parity_capture as capture
from prime_rl.utils import parity_smoke as process

KIND = "prime_rl_matched_attention_plan"
ASSIGNMENTS = {"english": 0, "math": 1, "finnish": 2, "code": 3}
SAMPLER_ORDER = (
    ("N1", "native"),
    ("N2", "native"),
    ("A1", "shadow"),
    ("A2", "shadow"),
    ("B1", "matched"),
    ("B2", "matched"),
    ("A3", "shadow"),
)
MATH_SOURCES = (
    "trainer/model.py",
    "trainer/parallel_dims.py",
    "trainer/rl/loss.py",
    "trainer/models/layers/lm_head.py",
    "trainer/rl/train.py",
    "inference/patches.py",
    "inference/hf_transformers_ops.py",
    "inference/vllm/worker/weight_transfer.py",
)
require = capture.require
write_json = process.write_json


def read(path):
    return json.loads(Path(path).read_text())


def safe_identity(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value), "Unsafe identity")
    return value


def validate_plan(plan):
    require(plan["schema_version"] == 1 and plan["kind"] == KIND, "Require a fixed diagnostic plan")
    require(type(plan["simulation"]) is bool, "Simulation lineage must be explicit")
    require(set(plan["phases"]) == {"fixed"}, "Diagnostic supports fixed only")
    require(
        plan["trainer_ranks"] == [0, 1, 2, 3] and plan["sampler_worker_ranks"] == [0],
        "Preserve four trainer peers and TP1 sampler",
    )
    require(plan["case_ranks"] == ASSIGNMENTS, "Original case/rank assignment changed")
    safe_identity(plan["session"])
    spec = plan["phases"]["fixed"]
    require(
        spec["checkpoint"] == "A" and spec["policy_version"] == 0 and spec["mode"] == "fixed_score",
        "Preserve original fixed A policy",
    )
    probes = spec["probes"]
    require(len(probes) == 4 and {p["case_id"] for p in probes} == set(ASSIGNMENTS), "Require all four original cases")
    for probe in probes:
        ids, mask = probe["prompt_token_ids"], probe["comparison_mask"]
        require(len(ids) > 1 and all(type(x) is int and x >= 0 for x in ids), "Invalid complete input IDs")
        require(
            len(mask) == len(ids) and all(type(x) is bool for x in mask) and any(mask) and not mask[0],
            "Invalid scored-position mask",
        )
        require(probe["loss_mask"] == mask, "Fixed loss/comparison masks differ")
    trainer = plan["runtime"]["trainer"]["effective_config"]
    model = trainer["native_model_config"]
    require(
        model["optimization_dtype"] == model["reduce_dtype"] == "float32",
        "Preserve original optimizer/reduction precision",
    )
    require(
        model["attn"] == "flash_attention_2" and model["impl"] == "hf" and model["cp"] == model["ep"] == 1,
        "Require original HF/FA2 CP1 EP1 path",
    )
    require(trainer["distributed_layout"] == {"processes": 4, "nodes": 1}, "Trainer topology changed")
    sampler = plan["runtime"]["sampler"]["effective_config"]
    require(
        sampler["tp_size"] == 1
        and sampler["attention_backend"] == "TRITON_ATTN"
        and type(sampler["chunked_prefill"]) is bool
        and not sampler["cuda_graphs"]
        and not sampler["compile"],
        "Require TP1 eager full-prefill Triton sampler",
    )
    return plan


def original_sampling(original, source):
    path = Path(original) / "journals" / "fixed.sampler.sampler-0.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    previous = None
    for sequence, event in enumerate(events, 1):
        require(
            event["sequence"] == sequence
            and event["previous"] == previous
            and event["receipt"] == capture.digest({k: v for k, v in event.items() if k != "receipt"}),
            "Original sampler journal chain changed",
        )
        previous = event["receipt"]
    require(
        events
        and events[0]["event"] == "opened"
        and events[0]["payload"]["plan"] == capture.digest(source)
        and events[0]["payload"]["phase"] == "fixed"
        and events[0]["payload"]["role"] == "sampler"
        and events[0]["payload"]["engine_id"] == "sampler-0",
        "Original sampler journal differs from plan",
    )
    starts = [event for event in events if event["event"] == "forward_start"]
    expected = {p["case_id"]: p for p in source["phases"]["fixed"]["probes"]}
    require(
        len(starts) == len(expected) and {e["payload"]["case_id"] for e in starts} == set(expected),
        "Original fixed sampler request population differs",
    )
    params = starts[0]["payload"]["sampling_params"]
    for start in starts:
        require(
            start["payload"]["sampling_params"] == params
            and start["payload"]["token_ids"] == expected[start["payload"]["case_id"]]["prompt_token_ids"],
            "Original sampling or prompt settings differ across cases",
        )
        ends = [
            event
            for event in events
            if event["event"] == "forward_end" and event["payload"]["start_sequence"] == start["sequence"]
        ]
        require(len(ends) == 1 and ends[0]["sequence"] > start["sequence"], "Original sampler request incomplete")
    require(not any(e["event"] == "failed" for e in events), "Original sampler execution failed")
    original_request = Path(original) / "request.json"
    if original_request.exists():
        require(read(original_request)["seed"] == params["seed"], "Original request and actual sampling seed differ")
    return (
        params,
        capture.file_digest(path),
        capture.file_digest(original_request) if original_request.exists() else None,
    )


def prepare(request, output):
    """Reuse the frozen original experiment; only evidence paths and diagnostic scope change."""
    root = Path(output).resolve()
    require(not root.exists(), "Use a fresh diagnostic output directory")
    require(
        request["schema_version"] == 1 and request["kind"] == "prime_rl_matched_attention_request",
        "Unknown request kind",
    )
    timeout = request["timeout_seconds"]
    require(
        type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0, "Positive finite timeout required"
    )
    for role, count in (("trainer", 4), ("sampler", 1)):
        process.validate_devices(request["devices"][role])
        require(len(request["devices"][role]) == count, "Original device topology required")
    require(not set(request["devices"]["trainer"]) & set(request["devices"]["sampler"]), "Overlapping devices")
    original = Path(request["original_capture"]).resolve()
    source = read(original / "plan.json")
    require(
        source["kind"] == "prime_rl_parity_plan" and set(source["phases"]) == {"fixed", "reloaded", "rollout"},
        "Keep original three-phase evidence intact",
    )
    require(capture.file_digest(original / "plan.json") == request["original_plan_sha256"], "Original plan changed")
    sampling, sampling_hash, original_request_hash = original_sampling(original, source)
    require(
        type(request["seed"]) is int and request["seed"] == sampling["seed"],
        "Request seed differs from original native fixed sampling",
    )
    plan = copy.deepcopy(source)
    plan.update(
        kind=KIND,
        session=safe_identity(request["session"]),
        case_ranks=dict(ASSIGNMENTS),
        phases={"fixed": source["phases"]["fixed"]},
        original_capture=str(original),
        original_plan_sha256=request["original_plan_sha256"],
        original_math_sources=retained_math_source_pins(
            request["original_source"], request["original_source_revision"], source["runtime"]
        ),
        original_source_revision=request["original_source_revision"],
        original_sampling_params=sampling,
        original_sampling_journal_sha256=sampling_hash,
        original_request_sha256=original_request_hash,
        capture_hidden_vectors=True,
        capture_attention_layers=[0, 1],
    )
    validate_plan(plan)
    root.mkdir(parents=True, mode=0o700)
    write_json(root / "request.json", request)
    write_json(root / "plan.json", plan)
    # Keep authored science byte-for-byte; child modes bind output paths explicitly.
    for role in ("trainer", "sampler"):
        source_path = Path(request[role + "_config"]).resolve()
        destination = root / (role + ".toml")
        destination.write_bytes(source_path.read_bytes())
    write_json(
        root / "preparation.json",
        {
            "plan": capture.digest(plan),
            "request_sha256": capture.file_digest(root / "request.json"),
            "source_plan": capture.digest(source),
            "configs": {role: capture.file_digest(root / (role + ".toml")) for role in ("trainer", "sampler")},
            "simulation": plan["simulation"],
            "runtime_qualified": False,
        },
    )
    return plan


def schedule(plan, engine):
    rows = []
    for case, rank in ASSIGNMENTS.items():
        labels = (("T1", "native"), ("T2", "native")) if engine == "trainer" else SAMPLER_ORDER
        for label, arm in labels:
            repeat = f"{plan['session']}.{case}.{label}"
            rows.append(
                {
                    "case_id": case,
                    "rank": rank if engine == "trainer" else 0,
                    "repeat_id": repeat,
                    "request_id": repeat,
                    "arm": arm,
                    "label": label,
                }
            )
    return rows


def probe_for(plan, case):
    return next(p for p in plan["phases"]["fixed"]["probes"] if p["case_id"] == case)


def verify_prepared(root):
    root = Path(root)
    plan = validate_plan(read(root / "plan.json"))
    receipt = read(root / "preparation.json")
    require(receipt["plan"] == capture.digest(plan), "Prepared plan changed")
    require(receipt["request_sha256"] == capture.file_digest(root / "request.json"), "Prepared request changed")
    require(
        plan["original_sampling_journal_sha256"]
        == capture.file_digest(Path(plan["original_capture"]) / "journals/fixed.sampler.sampler-0.jsonl"),
        "Original sampling evidence changed",
    )
    if plan["original_request_sha256"] is not None:
        require(
            plan["original_request_sha256"] == capture.file_digest(Path(plan["original_capture"]) / "request.json"),
            "Original request changed",
        )
    for role, expected in receipt["configs"].items():
        require(capture.file_digest(root / (role + ".toml")) == expected, "Prepared config changed")
    require(
        capture.file_digest(Path(plan["original_capture"]) / "plan.json") == plan["original_plan_sha256"],
        "Original plan changed",
    )
    return plan


def run(request, root, plan, *, commands=None):
    """Use the native owned-process boundary; injected commands must be explicit simulations."""
    root = Path(root).resolve()
    require(
        not any(os.environ.get(k) for k in ("PRIME_RL_PARITY_PLAN", "PRIME_RL_PARITY_OUTPUT", "PRIME_RL_PARITY_PHASE")),
        "Refuse inherited ordinary parity activation",
    )
    require(commands is None or plan["simulation"] is True, "Injected child commands are simulation only")
    if commands is None:
        process.require_rocm()
    require(signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0), "Use an independent controller without an alarm")
    with (root / "run-started.json").open("x") as claim:
        json.dump(
            {
                "kind": "prime_rl_matched_attention_attempt",
                "plan": capture.digest(plan),
                "request": capture.digest(request),
                "simulation": plan["simulation"],
                "pid": os.getpid(),
                "started_ns": time.time_ns(),
            },
            claim,
            allow_nan=False,
        )
        claim.write("\n")
        claim.flush()
        os.fsync(claim.fileno())
    directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    processes, receipts, cleanup_errors = [], [], []
    result = {
        "kind": "prime_rl_matched_attention_processes",
        "status": "failed",
        "simulation": plan["simulation"],
        "processes": receipts,
    }
    started = time.monotonic()
    deadline = started + request["timeout_seconds"]
    previous_alarm = signal.signal(signal.SIGALRM, process.deadline_expired)
    previous_term = signal.signal(signal.SIGTERM, process.interrupted)
    try:
        signal.setitimer(signal.ITIMER_REAL, request["timeout_seconds"])
        for role in ("trainer", "sampler"):
            if commands is None:
                argv = [sys.executable, "-m", "prime_rl.utils.matched_attention_driver", role, "--output", str(root)]
                if role == "trainer":
                    argv = [
                        sys.executable,
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        "--nproc_per_node=4",
                        *argv[1:],
                    ]
            else:
                argv = commands[role]
            environment = process.devices_environment(request["devices"][role])
            for key in ("PRIME_RL_PARITY_PLAN", "PRIME_RL_PARITY_OUTPUT", "PRIME_RL_PARITY_PHASE"):
                environment.pop(key, None)
            child = process.start_owned(role, argv, role, environment, root, processes, receipts)
            code = process.wait_owned(child, max(0, deadline - time.monotonic()))
            require(code == 0, role + " child failed; inspect retained log")
            process.stop(child)
        result["status"] = "captured"
    except BaseException as error:
        result.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            with process.blocked_shutdown_signals():
                for child, receipt in reversed(list(zip(processes, receipts, strict=True))):
                    try:
                        process.stop(child)
                    except (OSError, subprocess.TimeoutExpired) as error:
                        cleanup_errors.append(repr(error))
                    receipt["returncode"] = child.returncode
                    receipt["log_sha256"] = capture.file_digest(root / (receipt["name"] + ".log"))
                if cleanup_errors:
                    result.update(status="cleanup_failed", cleanup_errors=cleanup_errors)
                result["elapsed_seconds"] = time.monotonic() - started
                write_json(root / "processes.json", result)
        finally:
            signal.signal(signal.SIGALRM, previous_alarm)
            signal.signal(signal.SIGTERM, previous_term)
    require(not cleanup_errors, "Owned child cleanup failed")
    return result


def normal_rows(value, size, *, vector=False):
    if value.ndim >= 2 and value.shape[0] == 1:
        value = value[0]
    require(
        value.shape[0] == size and (value.ndim == 1 if vector else value.ndim == 2),
        "Only complete rows and singleton batch normalization supported",
    )
    return value.contiguous()


def save_forward(directory, metadata, tensors):
    from safetensors.torch import save

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    raw = save({k: v.detach().cpu().contiguous() for k, v in tensors.items()})
    (directory / "tensors.safetensors").write_bytes(raw)
    record = {
        **metadata,
        "schema_version": 1,
        "kind": "prime_rl_matched_attention_forward",
        "tensor_file": "tensors.safetensors",
        "tensor_sha256": capture.file_digest(directory / "tensors.safetensors").removeprefix("sha256:"),
        "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in tensors.items()},
    }
    write_json(directory / "record.json", record)
    return directory / "record.json"


def load_forward(path):
    from prime_rl.utils.attention_replay import tensor_record

    record, tensors = tensor_record(Path(path))
    require(
        record["kind"] == "prime_rl_matched_attention_forward" and record["completed"] is True,
        "Incomplete diagnostic forward",
    )
    return {**record, "tensors": tensors}


def comparison_operands(values, *, sampler):
    """Compare consumed logical cache values; physical allocation remains in raw evidence."""
    if not sampler:
        return values
    from prime_rl.utils.attention_observer import dense_cache

    keys, vals, offsets = dense_cache(values["kv_cache"], values["compact_block_table"], values["seq_lens"])
    physical = {"kv_cache", "block_table", "compact_block_table", "slot_mapping"}
    result = {name: value for name, value in values.items() if name not in physical}
    result.update(cached_key=keys, cached_value=vals, cache_offsets=offsets)
    return result


def assemble_forward(plan, root, row, context, scores, end, settings, journal):
    import torch
    from safetensors.torch import load

    from prime_rl.utils.attention_replay import load_observation, tensor_record, validate_journal

    hidden, tensors = tensor_record(Path(end["hidden_record"]))
    layer, layer_tensors = tensor_record(Path(end["layer1_record"]))
    for record in (hidden, layer):
        require(record["forward_context"] == context, "Boundary belongs to another request")
    require(hidden["forward_completed"] is True and hidden["capture_error"] is None, "Model forward incomplete")
    require(
        layer["boundary"] == "decoder_layer1_input",
        "Missing actual layer-one input",
    )
    validate_journal(Path(journal), plan, context)
    probe = probe_for(plan, row["case_id"])
    size = len(probe["prompt_token_ids"])
    ids = normal_rows(tensors["input_ids"], size, vector=True)
    positions = normal_rows(tensors["positions"], size, vector=True)
    require(
        ids.tolist() == probe["prompt_token_ids"] and positions.tolist() == list(range(size)),
        "Captured tokens or positions changed",
    )
    chosen = [i for i, selected in enumerate(probe["comparison_mask"]) if selected]
    require(
        len(scores) == size and all(type(scores[i]) in (float, int) and math.isfinite(scores[i]) for i in chosen),
        "Missing or invalid scored positions",
    )
    values = {
        "input_ids": ids,
        "positions": positions,
        "score_positions": torch.tensor(chosen, dtype=torch.long),
        "logprobs": torch.tensor([scores[i] for i in chosen], dtype=torch.float64),
        "norm_output": normal_rows(tensors["norm_output"], size),
        "layer1_input": normal_rows(layer_tensors["layer1_input"], size),
    }
    for name, value in tensors.items():
        if name not in ("input_ids", "positions", "norm_output"):
            values["hidden_" + name] = normal_rows(value, size)
    from prime_rl.utils.attention_observer import same_bytes

    if "decoder1_input" in tensors:
        require(
            same_bytes(normal_rows(tensors["decoder1_input"], size), values["layer1_input"]),
            "Layer-one boundary captures disagree",
        )
    evidence_files = [Path(end["hidden_record"]), Path(end["layer1_record"]), *map(Path, end["attention_records"])]
    attention = {}
    observation_facts = {}
    for path in end["attention_records"]:
        event, observed = load_observation(path, Path(root) / "plan.json", journal)
        require(
            event["forward_context"] == context and event["verified_case_id"] == row["case_id"],
            "Attention belongs to another request",
        )
        require(event["layer"] not in attention, "Duplicate attention layer")
        attention[event["layer"]] = str(path)
        observation_facts[str(event["layer"])] = {
            k: event.get(k)
            for k in (
                "runtime",
                "native_attention",
                "fa_dispatch",
                "execution_context",
                "module_options",
                "kwargs",
                "kernel_options",
                "requires_grad",
                "projection_input_requires_grad",
            )
        }
        for name, value in comparison_operands(observed, sampler=event["sampler"]).items():
            values[f"layer{event['layer']}_{name}"] = value
    require(set(attention) == ({0, 1} if row["arm"] == "native" else {1}), "Unexpected native attention inventory")
    if row["arm"] != "native":
        probe_record = read(end["probe_record"])
        require(
            probe_record["status"] == "returned"
            and probe_record["forward_context"] == context
            and probe_record["repeat_id"] == row["repeat_id"],
            "Missing joined intervention record",
        )
        raw = (Path(end["probe_record"]).parent / probe_record["tensor_file"]).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == probe_record["tensor_sha256"], "Intervention tensor hash changed")
        callback = end["callback_qualification"]
        require(capture.file_digest(callback["record"]) == callback["sha256"], "Callback witness changed")
        dispatch = read(callback["record"])
        require(
            dispatch == {k: v for k, v in callback.items() if k not in ("qualified", "record", "sha256")},
            "Callback acknowledgment differs from dispatch witness",
        )
        qualified = dispatch["callback_source_verified"] is True and dispatch["gpu_execution"] is True
        require(callback["qualified"] is qualified, "Callback qualification contradicts observed dispatch")
        require(
            dispatch["simulation"] is plan["simulation"] and probe_record["simulation"] is plan["simulation"],
            "Mixed simulation lineage",
        )
        require(
            qualified
            or (
                plan["simulation"] is True
                and dispatch["gpu_execution"] is False
                and dispatch["callback_source_verified"] is False
            ),
            "Native callbacks not qualified",
        )
        require(
            dispatch["core_record_sha256"] == capture.file_digest(end["probe_record"]),
            "Dispatch/core record join changed",
        )
        require(
            probe_record["arm"] == dispatch["arm"] == row["arm"]
            and probe_record["consumed_source"] == ("triton_native" if row["arm"] == "shadow" else "fa2_shadow"),
            "Consumed output belongs to another arm",
        )
        require(
            capture.file_digest(callback["call_record"]) == callback["call_record_sha256"],
            "Layer-zero call facts changed",
        )
        call = read(callback["call_record"])
        require(
            call["kind"] == "prime_rl_matched_attention_call"
            and call["arm"] == row["arm"]
            and call["forward_context"] == context,
            "Layer-zero call belongs to another arm/request",
        )
        native_event = call["native_operand_event"]
        require(
            probe_record["layer"] == native_event["layer"] == 0 and native_event["sampler"] is True,
            "Intervention evidence is not sampler layer zero",
        )
        require(native_event["forward_context"] == context, "Layer-zero operands belong to another request")
        observation_facts["0"] = {
            k: native_event.get(k)
            for k in (
                "runtime",
                "native_attention",
                "fa_dispatch",
                "execution_context",
                "module_options",
                "kwargs",
                "kernel_options",
                "requires_grad",
                "projection_input_requires_grad",
            )
        }
        trainer = load_forward(Path(root) / "forwards" / f"{plan['session']}.{row['case_id']}.T1" / "record.json")
        require(
            probe_record["trainer_evidence"]["plan"] == capture.digest(plan)
            and probe_record["trainer_evidence"]["observation"]
            == capture.file_digest(trainer["attention_records"]["0"]).removeprefix("sha256:"),
            "Intervention used another trainer reference",
        )
        evidence_files.extend(map(Path, (end["probe_record"], callback["record"], callback["call_record"])))
        retained = load(raw)
        inputs = {name.removeprefix("input_"): value for name, value in retained.items() if name.startswith("input_")}
        for name, value in comparison_operands(inputs, sampler=True).items():
            values["layer0_" + name] = value
        values["layer0_output"] = retained["consumed"]
    for path in list(evidence_files):
        record = read(path)
        if "tensor_file" in record:
            require(Path(record["tensor_file"]).name == record["tensor_file"], "Unsafe retained tensor path")
            evidence_files.append(path.parent / record["tensor_file"])
    metadata = {
        **row,
        "session": plan["session"],
        "engine": "sampler" if context.get("loaded_generation") else "trainer",
        "checkpoint": context["checkpoint"],
        "policy_version": context["policy_version"],
        "completed": True,
        "simulation": plan["simulation"],
        "settings": settings,
        "cache_reset": context.get("cache_reset"),
        "forward_context": context,
        "journal": str(journal),
        "worker_end": end,
        "native_callback_qualified": end.get("callback_qualification", {}).get("qualified", False),
        "attention_records": attention,
        "raw_prompt_scores": scores,
        "comparison_normalization": "Complete logical consumed K/V and active metadata; raw physical allocation and unused cache tails retained separately",
        "execution_context": hidden.get("execution_context"),
        "requires_grad": hidden.get("requires_grad"),
        "observation_facts": observation_facts,
        "evidence_sha256": {str(path): capture.file_digest(path) for path in evidence_files},
    }
    return save_forward(Path(root) / "forwards" / row["repeat_id"], metadata, values)


def require_worker_joins(acks, loaded, context):
    require(len(acks) == len(loaded) == 1, "Unexpected worker set")
    ack, worker = acks[0], loaded[0]
    for key in ("rank", "generation", "load_nonce", "checkpoint", "policy_version"):
        require(ack[key] == worker[key], "Worker load identity changed: " + key)
    for key in ("request_id", "repeat_id", "forward_start_receipt", "cache_reset"):
        require(ack[key] == context[key], "Worker request join changed: " + key)
    require(ack["context"] == context, "Worker context differs")
    require(ack["load_state_sha256"] == capture.digest(worker), "Worker loaded state changed")
    return ack


def validate_output(output, context, probe):
    require(
        output is not None and output.finished and output.request_id == context["request_id"],
        "Incomplete or stale request output",
    )
    require(
        output.prompt_token_ids == probe["prompt_token_ids"] and len(output.outputs) == 1,
        "Prompt/output population changed",
    )
    require(len(output.outputs[0].token_ids) == 1, "Fixed diagnostic expects one completion trigger")
    scores = capture.selected_logprobs(probe["prompt_token_ids"], output.prompt_logprobs)
    for index, chosen in enumerate(probe["comparison_mask"]):
        if chosen:
            require(scores[index] is not None and math.isfinite(scores[index]), "Selected score missing")
    return scores


async def sample_schedule(engine, plan, root, params, *, assemble=assemble_forward):
    root = Path(root)
    require(assemble is assemble_forward or plan["simulation"] is True, "Injected assembler is simulation only")
    journal = capture.Journal(plan, "fixed", "sampler", "sampler-0", root=root / "journals")
    verify_trainer_repeats(plan, root)
    require(
        capture.sampling_snapshot(params) == plan["original_sampling_params"],
        "Resolved fixed sampling settings changed",
    )
    loaded = None
    closed = False
    records = []
    try:
        checkpoint = capture.digest(plan["checkpoints"]["A"]["files"])
        start = journal.begin("load", {"checkpoint": checkpoint, "path": plan["checkpoints"]["A"]["directory"]})
        loaded = await engine.collective_rpc(
            "diagnostic_load", args=(str(root / "plan.json"), str(root / "workers"), start["receipt"])
        )
        require(len(loaded) == 1 and loaded[0]["rank"] == 0, "Unexpected sampler workers")
        worker = loaded[0]
        require(
            worker["plan"] == capture.digest(plan)
            and worker["phase"] == "fixed"
            and worker["checkpoint"] == checkpoint
            and worker["policy_version"] == 0
            and worker["load_nonce"] == start["receipt"]
            and type(worker["generation"]) is int
            and worker["generation"] > 0,
            "Loaded worker identity differs",
        )
        journal.loaded(checkpoint, {"workers": loaded, "native_load_completed": True, "cache_reset": None})
        for row in schedule(plan, "sampler"):
            probe = probe_for(plan, row["case_id"])
            reset = await engine.reset_prefix_cache(reset_running_requests=False, reset_connector=True)
            require(reset is True, "Cache reset must acknowledge exactly True")
            cache_reset = {"repeat_id": row["repeat_id"], "acknowledged": True}
            journal.emit("cache_reset", {**row, "acknowledgment": cache_reset})
            journal.start_forward(
                {
                    **row,
                    "token_ids": probe["prompt_token_ids"],
                    "sampling_params": capture.sampling_snapshot(params),
                    "cache_reset": cache_reset,
                }
            )
            context = capture.forward_observation_context(
                journal,
                **row,
                session=plan["session"],
                cache_reset=cache_reset,
                loaded_generation=worker["generation"],
                load_nonce=worker["load_nonce"],
            )
            reference = None
            if row["arm"] != "native":
                fresh = load_forward(root / "forwards" / f"{plan['session']}.{row['case_id']}.T1" / "record.json")
                reference = {
                    "observation": fresh["attention_records"]["0"],
                    "plan": str(root / "plan.json"),
                    "journal": fresh["journal"],
                }
            bound = await engine.collective_rpc("diagnostic_begin", args=(context, row["arm"], reference))
            require_worker_joins(bound, loaded, context)
            journal.emit("worker_bound", {"workers": bound})
            output = None
            async for event in engine.generate(
                {"prompt_token_ids": probe["prompt_token_ids"]}, params, request_id=context["request_id"]
            ):
                require(event.request_id == context["request_id"], "Generation stream returned stale request ID")
                output = event
            scores = validate_output(output, context, probe)
            journal.emit(
                "scored",
                {**row, "scores": scores, "score_positions": [i for i, x in enumerate(probe["comparison_mask"]) if x]},
            )
            ended = await engine.collective_rpc("diagnostic_end", args=(context["request_id"],))
            end = require_worker_joins(ended, loaded, context)
            require(end["wrapper_restored"] is True, "Wrapper restoration unacknowledged")
            journal.emit("worker_ended", {"workers": ended})
            journal.end_forward()
            path = assemble(
                plan,
                root,
                row,
                context,
                scores,
                end,
                {
                    "runtime": plan["runtime"]["sampler"],
                    "loaded": worker,
                    "sampling": capture.sampling_snapshot(params),
                },
                journal.path,
            )
            records.append(str(path))
            if row["label"] == "N2" and not plan["simulation"]:
                from prime_rl.utils.matched_attention_probe import compare_forward_repeats

                native_rows = [
                    load_forward(root / "forwards" / f"{plan['session']}.{row['case_id']}.{label}" / "record.json")
                    for label in ("N1", "N2")
                ]
                control = {
                    "repeat": compare_forward_repeats(*native_rows),
                    "original_context": original_context_control(plan, root, native_rows[0]),
                }
                target = root / "sampler-context-controls"
                target.mkdir(exist_ok=True)
                write_json(target / (row["case_id"] + ".json"), control)
                require(
                    control["repeat"]["byte_exact"] and control["original_context"]["interpretation_qualified"],
                    "Sampler direct-engine baseline differs or is unobserved; intervention blocked",
                )
        acks = await engine.collective_rpc("diagnostic_close")
        require(
            acks == [{"rank": worker["rank"], "generation": worker["generation"], "closed": True}],
            "Sampler close not acknowledged",
        )
        closed = True
        journal.emit("closed", {"workers": acks})
        write_json(
            root / "sampler-records.json", {"records": records, "closed": True, "simulation": plan["simulation"]}
        )
    except BaseException as error:
        journal.fail(error)
        raise
    finally:
        if loaded is not None and not closed:
            try:
                acks = await engine.collective_rpc("diagnostic_close")
                journal.emit("failure_cleanup", {"workers": acks})
            except BaseException as cleanup_error:
                journal.emit("cleanup_failed", {"error": repr(cleanup_error)})
        journal.file.close()
    return records


def sampler_main(root):
    root = Path(root).resolve()
    plan = verify_prepared(root)
    trainer_controls = verify_trainer_repeats(plan, root)
    require(
        all(row.get("original_context", {}).get("interpretation_qualified") for row in trainer_controls.values()),
        "Trainer direct-forward context differs or is unobserved; collect an enriched ordinary-route reference first",
    )
    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.inference.server import setup_vllm_env
    from prime_rl.utils.process import DEFAULT_COMMON_ENV_VARS, DEFAULT_INFERENCE_ENV_VARS

    config = InferenceConfig.model_validate(tomllib.loads((root / "sampler.toml").read_text()))
    original = plan["runtime"]["sampler"]["effective_config"]["native_inference_config"]
    require(config.model_dump(mode="json") == original, "Inference configuration differs from frozen runtime")
    os.environ.update({**DEFAULT_COMMON_ENV_VARS, **DEFAULT_INFERENCE_ENV_VARS, **config.env_vars})
    setup_vllm_env(config)
    from vllm import SamplingParams
    from vllm.entrypoints.openai.api_server import build_async_engine_client

    from prime_rl.inference.vllm.server import resolve_server_args

    args = resolve_server_args(config, config.vllm_extra)
    args.worker_extension_cls = "prime_rl.inference.vllm.worker.matched_attention.MatchedAttentionWorker"
    params = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        logprobs=1,
        prompt_logprobs=1,
        seed=read(root / "request.json")["seed"],
        max_tokens=1,
    )

    async def execute():
        async with build_async_engine_client(args) as engine:
            await sample_schedule(engine, plan, root, params)
        write_json(root / "sampler-shutdown.json", {"engine_context_exited": True, "simulation": plan["simulation"]})

    asyncio.run(execute())


def trainer_main(root):
    root = Path(root).resolve()
    plan = verify_prepared(root)
    require(
        not any(os.environ.get(k) for k in ("PRIME_RL_PARITY_PLAN", "PRIME_RL_PARITY_OUTPUT", "PRIME_RL_PARITY_PHASE")),
        "Diagnostic must not inherit ordinary parity activation",
    )
    from prime_rl.configs.trainer import TrainerConfig
    from prime_rl.utils.process import DEFAULT_COMMON_ENV_VARS, DEFAULT_TRAINER_ENV_VARS

    config = TrainerConfig.model_validate(tomllib.loads((root / "trainer.toml").read_text()))
    resolved = config.model_dump(mode="json")
    effective = plan["runtime"]["trainer"]["effective_config"]
    require(
        {k: v for k, v in resolved["model"].items() if k != "name"} == effective["native_model_config"],
        "Trainer model settings changed",
    )
    require(
        {k: v for k, v in resolved.items() if k not in ("model", "output_dir")} == effective["native_trainer_config"],
        "Trainer numerical settings changed",
    )
    os.environ.update({**DEFAULT_COMMON_ENV_VARS, **DEFAULT_TRAINER_ENV_VARS, **config.env_vars})
    from datetime import timedelta

    import torch
    import torch.distributed as dist
    from safetensors.torch import save

    import prime_rl._compat  # noqa: F401
    from prime_rl.trainer.model import forward, reshard_module, setup_model
    from prime_rl.trainer.parallel_dims import get_parallel_dims, resolve_ep
    from prime_rl.trainer.rl.loss import selective_log_softmax, shift_tensor_left
    from prime_rl.trainer.runs import setup_multi_run_manager
    from prime_rl.trainer.utils import setup_torch_distributed
    from prime_rl.trainer.world import get_world
    from prime_rl.utils.act_offloading import maybe_activation_offloading
    from prime_rl.utils.attention_observer import AttentionObserver, runtime_pin
    from prime_rl.utils.hidden_observer import HiddenObserver, _snapshot, decoder_inputs
    from prime_rl.utils.logger import setup_logger

    world = get_world()
    require(world.world_size == world.local_world_size == 4, "Preserve four local trainer ranks")
    setup_logger(config.log.level, json_logging=config.log.json_logging)
    setup_torch_distributed(
        timeout=timedelta(seconds=config.dist_timeout_seconds), enable_gloo=config.model.fsdp_cpu_offload
    )
    torch.set_float32_matmul_precision(config.matmul_precision)
    config.output_dir = root / "trainer"
    setup_multi_run_manager(
        config.output_dir, config.max_concurrent_runs, torch.device("cuda", world.local_rank), config.model.lora
    )
    resolve_ep(config.model)
    journal = capture.Journal(plan, "fixed", "trainer", f"trainer-{world.rank}", root=root / "journals")
    records = []
    try:
        capture.verify_tokenizer(plan, config.tokenizer.name)
        checkpoint = capture.verified_checkpoint(plan, "fixed", config.model.name)
        journal.begin("load", {"checkpoint": checkpoint, "native_config": resolved, "rank": world.rank})
        model = setup_model(config.model, get_parallel_dims(config.model), False)
        require(
            model.config.use_cache is False and model.training and torch.is_grad_enabled(),
            "Preserve native trainer train/grad mode and disabled cache",
        )
        require(
            capture.verified_checkpoint(plan, "fixed", config.model.name) == checkpoint,
            "Checkpoint changed during load",
        )
        native_settings = {
            "use_cache": False,
            "training": model.training,
            "grad_enabled": torch.is_grad_enabled(),
            "activation_checkpoint": resolved["model"]["ac"],
            "activation_offloading": resolved["model"]["ac_offloading"],
            "native_model_config": effective["native_model_config"],
            "runtime": runtime_pin(),
            "model_class": type(model).__module__ + "." + type(model).__qualname__,
            "hf_config": model.config.to_dict(),
            "math_sources": math_source_pins(),
        }
        journal.loaded(checkpoint, {"native_load_completed": True, "cache_reset": None, "settings": native_settings})
        for row in [r for r in schedule(plan, "trainer") if r["rank"] == world.rank]:
            dist.barrier()
            probe = probe_for(plan, row["case_id"])
            size = len(probe["prompt_token_ids"])
            ids = torch.tensor([probe["prompt_token_ids"]], device="cuda", dtype=torch.long)
            positions = torch.arange(size, device="cuda", dtype=torch.long).unsqueeze(0)
            journal.start_forward({**row, "sequence_lengths": [size], "token_ids": probe["prompt_token_ids"]})
            context = capture.forward_observation_context(journal, **row, session=plan["session"], cache_reset=None)
            directory = root / "trainer-observations" / row["repeat_id"]
            identity = {
                "plan": capture.digest(plan),
                "phase": "fixed",
                "checkpoint": checkpoint,
                "engine_id": f"trainer-{world.rank}",
                "policy_version": 0,
                "loaded_receipt": journal.ack["receipt"],
            }
            observer = HiddenObserver(model, directory, identity, require_context=True)
            layer_values = []

            def layer_input(module, args, kwargs):
                require(not layer_values, "Repeated decoder-layer-one entry")
                layer_values.append(_snapshot(decoder_inputs(module, args, kwargs)[0]))

            handle = model.model.layers[1].register_forward_pre_hook(layer_input, with_kwargs=True)
            try:
                observer.attention_observer = AttentionObserver(model, observer, [0, 1])
                observer.set_context(context)
                with maybe_activation_offloading(config.model.ac_offloading):
                    out = forward(
                        model,
                        ids,
                        positions,
                        labels=shift_tensor_left(ids),
                        temperature=torch.ones_like(ids, dtype=torch.float32),
                        seq_lens=torch.tensor([size], device="cuda", dtype=torch.long),
                    )
                if out.get("logprobs") is None:
                    require(out.get("logits") is not None, "Native forward produced no logits/logprobs")
                    out["logprobs"] = selective_log_softmax(out["logits"], shift_tensor_left(ids))
                scores = [None] + out["logprobs"][0, :-1].detach().double().cpu().tolist()
                require(len(layer_values) == 1, "Missing decoder layer-one input")
                observer.clear_context(context["forward_start_receipt"])
            finally:
                handle.remove()
                observer.close()
            raw = save({"layer1_input": layer_values[0]})
            layer_path = directory / "layer1.json"
            (directory / "layer1.safetensors").write_bytes(raw)
            write_json(
                layer_path,
                {
                    "boundary": "decoder_layer1_input",
                    "forward_context": context,
                    "tensor_file": "layer1.safetensors",
                    "tensor_sha256": capture.file_digest(directory / "layer1.safetensors").removeprefix("sha256:"),
                    "tensors": {
                        "layer1_input": {"shape": list(layer_values[0].shape), "dtype": str(layer_values[0].dtype)}
                    },
                },
            )
            journal.emit("scored", {**row, "scores": scores})
            journal.end_forward()
            end = {
                "hidden_record": str(directory / "forward-000001.json"),
                "layer1_record": str(layer_path),
                "attention_records": [str(p) for p in sorted((directory / "attention").glob("*.json"))],
                "wrapper_restored": True,
            }
            records.append(str(assemble_forward(plan, root, row, context, scores, end, native_settings, journal.path)))
            del out, ids, positions
            reshard_module(model)
            journal.emit("resharded", {"repeat_id": row["repeat_id"], "method": "native_reshard_module"})
            dist.barrier()
        write_json(root / f"trainer-records-{world.rank}.json", {"records": records, "simulation": plan["simulation"]})
    except BaseException as error:
        journal.fail(error)
        raise
    finally:
        journal.file.close()
        dist.destroy_process_group()


def retained_math_source_pins(checkout, revision, runtime):
    require(
        isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision),
        "Original source requires a full immutable commit",
    )
    require(
        all(runtime[role]["producer_revision"] == revision for role in ("trainer", "sampler")),
        "Original source revision differs from retained producer runtime",
    )
    source = Path(checkout).resolve()
    actual = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"], cwd=source, text=True
    ).strip()
    require(actual == revision, "Original source revision did not resolve exactly")
    return {
        path: "sha256:"
        + hashlib.sha256(
            subprocess.check_output(["git", "show", revision + ":src/prime_rl/" + path], cwd=source)
        ).hexdigest()
        for path in MATH_SOURCES
    }


def math_source_pins():
    root = Path(__file__).resolve().parents[1]
    return {path: capture.file_digest(root / path) for path in MATH_SOURCES}


def verify_trainer_repeats(plan, root):
    from prime_rl.utils.matched_attention_probe import compare_forward_repeats

    result = {}
    for case in ASSIGNMENTS:
        rows = [
            load_forward(Path(root) / "forwards" / f"{plan['session']}.{case}.{label}" / "record.json")
            for label in ("T1", "T2")
        ]
        comparison = compare_forward_repeats(*rows)
        require(comparison["byte_exact"], "Fresh trainer repetitions differ; sampler intervention blocked")
        result[case] = {"repeat": comparison}
        if not plan["simulation"]:
            result[case]["original_context"] = original_context_control(plan, root, rows[0])
    write_json(Path(root) / "trainer-controls.json", {"cases": result, "simulation": plan["simulation"]})
    return result


def validate_chronology(plan, path, rows):
    events = [json.loads(line) for line in Path(path).read_text().splitlines()]
    previous = None
    for sequence, event in enumerate(events, 1):
        require(
            event["sequence"] == sequence
            and event["previous"] == previous
            and event["receipt"] == capture.digest({k: v for k, v in event.items() if k != "receipt"}),
            "Broken controller journal",
        )
        previous = event["receipt"]
    require(
        events[0]["payload"]["plan"] == capture.digest(plan)
        and not any(e["event"] in ("failed", "cleanup_failed", "failure_cleanup") for e in events),
        "Failed or foreign controller journal",
    )
    starts = [e for e in events if e["event"] == "forward_start"]
    require(len(starts) == len(rows), "Missing or duplicate forward")
    loaded = [e for e in events if e["event"] == "loaded"]
    require(len(loaded) == 1, "One loaded lifetime required")
    for index, (start, row) in enumerate(zip(starts, rows, strict=True)):
        for key in ("repeat_id", "request_id", "case_id", "arm", "rank", "label"):
            require(start["payload"][key] == row[key], "Execution order/identity changed: " + key)
        stop = starts[index + 1]["sequence"] - 1 if index + 1 < len(starts) else len(events)
        segment = events[start["sequence"] : stop]
        ends = [e for e in segment if e["event"] == "forward_end"]
        require(
            len(ends) == 1 and ends[0]["payload"]["start_sequence"] == start["sequence"],
            "Forward completion not joined",
        )
        if "cache_reset" in start["payload"]:
            reset = events[start["sequence"] - 2]
            require(
                reset["event"] == "cache_reset"
                and reset["payload"]["repeat_id"] == row["repeat_id"]
                and reset["payload"]["acknowledgment"] == {"repeat_id": row["repeat_id"], "acknowledged": True},
                "Missing preceding cache reset",
            )
            ordering = [e["event"] for e in segment if e["event"] != "cache_reset"]
            if index + 1 == len(starts):
                ordering = [e for e in ordering if e != "closed"]
            require(
                ordering == ["worker_bound", "scored", "worker_ended", "forward_end"],
                "Bind/forward/score/end chronology changed",
            )
    return events


def original_context_control(plan, root, record):
    """Retain original-path comparisons and explicitly expose missing context proof."""
    from prime_rl.utils.attention_replay import load_observation, tensor_record

    original = Path(plan["original_capture"])
    engine = record["engine"]
    rank = ASSIGNMENTS[record["case_id"]] if engine == "trainer" else 0
    journal = original / "journals" / f"fixed.{engine}.{engine}-{rank}.jsonl"
    candidates = original / "journals" / "hidden" / "fixed" / f"{engine}-{rank}"
    if not candidates.exists():
        candidates = original / "hidden" / "fixed" / f"{engine}-{rank}"
    found = []
    for path in candidates.rglob("attention-*-layer-*.json"):
        event, tensors = load_observation(path, original / "plan.json", journal)
        if event["layer"] == 0 and event["verified_case_id"] == record["case_id"]:
            found.append((path, event, tensors))
    require(len(found) == 1, "Original native case/rank observation missing or duplicated")
    path, event, values = found[0]
    hidden, old = tensor_record(path.parent.parent / event["hidden_forward_record"])
    size = len(probe_for(plan, record["case_id"])["prompt_token_ids"])
    require(
        old["input_ids"].reshape(-1).tolist() == record["tensors"]["input_ids"].tolist(), "Original input IDs differ"
    )
    comparisons = {
        "norm_output": difference_metrics(normal_rows(old["norm_output"], size), record["tensors"]["norm_output"])
    }
    for key, value in comparison_operands(values, sampler=event["sampler"]).items():
        current = record["tensors"].get("layer0_" + key)
        require(current is not None, "Missing original operand in fresh capture")
        if value.dtype.is_floating_point:
            comparisons["layer0_" + key] = difference_metrics(value, current)
        else:
            from prime_rl.utils.attention_observer import same_bytes

            comparisons["layer0_" + key] = {"exact": same_bytes(value, current)}
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    if engine == "sampler":
        score_rows = [
            e["payload"]
            for e in events
            if e["event"] == "sampler_record" and e["payload"]["case_id"] == record["case_id"]
        ]
        require(len(score_rows) == 1, "Original sampler score population changed")
        require(
            score_rows[0]["token_ids"] == record["tensors"]["input_ids"].tolist(),
            "Original sampler score tokens changed",
        )
        scores = score_rows[0]["logprobs"]
    else:
        exports = [
            json.loads(line)
            for line in (original / "fixed" / "run_default" / "token_exports" / "step_1" / f"rank_{rank}.jsonl")
            .read_text()
            .splitlines()
        ]
        require(len(exports) == 1, "Original trainer score population changed")
        require(
            exports[0]["token_ids"] == record["tensors"]["input_ids"].tolist()
            and exports[0]["position_ids"] == record["tensors"]["positions"].tolist(),
            "Original trainer score token positions changed",
        )
        scores = exports[0]["trainer_logprobs"]
    import torch

    selected = record["tensors"]["score_positions"].tolist()
    comparisons["logprobs"] = difference_metrics(
        torch.tensor([scores[i] for i in selected], dtype=torch.float64), record["tensors"]["logprobs"]
    )
    for key, value in old.items():
        if key not in ("input_ids", "positions", "norm_output") and "hidden_" + key in record["tensors"]:
            comparisons["hidden_" + key] = difference_metrics(
                normal_rows(value, size), record["tensors"]["hidden_" + key]
            )
    source_matches = math_source_pins() == plan["original_math_sources"]
    fresh_facts = record.get("observation_facts", {}).get("0", {})
    source_runtime_matches = all(
        event.get(key) == fresh_facts.get(key) for key in ("runtime", "native_attention", "fa_dispatch")
    )
    missing = []
    old_context = hidden.get("execution_context")
    fresh_context = record.get("execution_context")
    if old_context is None or fresh_context is None:
        missing.append("Actual train/grad/inference/checkpoint-wrapper context was not recorded")
    if "decoder1_input" not in old:
        missing.append("Original decoder-layer-one input before its input norm was not captured")
    else:
        comparisons["layer1_input"] = difference_metrics(
            normal_rows(old["decoder1_input"], size), record["tensors"]["layer1_input"]
        )
    requires_grad_matches = hidden.get("requires_grad") is not None and hidden["requires_grad"] == record.get(
        "requires_grad"
    )
    context_matches = old_context is not None and old_context == fresh_context and requires_grad_matches
    measured_exact = all(row["exact"] for row in comparisons.values())
    return {
        "comparisons": comparisons,
        "unchanged_math_sources": source_matches,
        "native_source_runtime_matches": source_runtime_matches,
        "original_observation": capture.file_digest(path),
        "original_journal": capture.file_digest(journal),
        "original_plan": plan["original_plan_sha256"],
        "original_context": old_context,
        "fresh_context": fresh_context,
        "original_context_proven": not missing and context_matches,
        "missing_context": missing,
        "path_difference": "forward-only native trainer"
        if engine == "trainer"
        else "direct async engine instead of HTTP token endpoint",
        "interpretation_qualified": not missing
        and context_matches
        and measured_exact
        and source_matches
        and source_runtime_matches,
    }


def difference_metrics(left, right):
    import torch

    from prime_rl.utils.attention_observer import same_bytes

    require(
        left.shape == right.shape and left.dtype == right.dtype and left.numel() > 0, "Comparison shape/dtype differs"
    )
    require(torch.isfinite(left).all() and torch.isfinite(right).all(), "Nonfinite comparison")
    delta = right.double() - left.double()
    absolute = delta.abs()
    return {
        "exact": same_bytes(left, right),
        "elements": delta.numel(),
        "different_elements": int(torch.count_nonzero(delta)),
        "mean_abs": absolute.mean().item(),
        "max_abs": absolute.max().item(),
        "rms": delta.square().mean().sqrt().item(),
        "signed_mean": delta.mean().item(),
        "p99_abs": torch.sort(absolute.reshape(-1)).values[math.ceil(delta.numel() * 0.99) - 1].item(),
    }


def fixed_score_check(trainer, sampler, tolerance):
    import torch

    require(trainer.shape == sampler.shape and trainer.ndim == 1, "Score population differs")
    require(trainer.numel() >= tolerance["min_tokens_per_case"], "Insufficient fixed-score tokens")
    require(
        torch.isfinite(trainer).all()
        and torch.isfinite(sampler).all()
        and (trainer > tolerance["logprob_floor"]).all()
        and (sampler > tolerance["logprob_floor"]).all(),
        "Invalid or sentinel prompt scores",
    )
    delta = trainer.double() - sampler.double()
    ratio, k3 = delta.exp(), delta.expm1() - delta
    require(torch.isfinite(ratio).all() and (ratio > 0).all() and torch.isfinite(k3).all(), "Invalid probability ratio")
    absolute = delta.abs().sort().values
    metrics = {
        "tokens": delta.numel(),
        "signed_mean_delta": delta.mean().item(),
        "mean_abs_delta": absolute.mean().item(),
        "max_abs_delta": absolute.max().item(),
        "p99_abs_delta": absolute[math.ceil(delta.numel() * 0.99) - 1].item(),
        "mean_pointwise_k3_fp64": k3.mean().item(),
        "importance_ratio_mean": ratio.mean().item(),
    }
    failures = [
        {"metric": key, "observed": metrics[key], "limit": limit}
        for key, limit in tolerance["limits"].items()
        if metrics[key] > limit
    ]
    return {
        "metrics": metrics,
        "failures": failures,
        "passed": not failures,
        "definition": "delta=trainer_logp-sampler_logp; ratio=exp(delta); pointwise k3=expm1(delta)-delta in fp64; nearest-rank p99",
        "scope": "Original fixed per-case tripwires; not three-phase parity qualification",
    }


def validate_forward_receipts(plan, root, expected, record):
    import torch

    from prime_rl.utils.attention_replay import validate_journal

    for key, value in expected.items():
        require(record[key] == value, "Normalized forward identity differs: " + key)
    context = record["forward_context"]
    probe = probe_for(plan, record["case_id"])
    values = record["tensors"]
    require(values["input_ids"].tolist() == probe["prompt_token_ids"], "Full token population differs from plan")
    require(
        values["positions"].tolist() == list(range(len(probe["prompt_token_ids"]))), "Full positions differ from plan"
    )
    selected = [i for i, enabled in enumerate(probe["comparison_mask"]) if enabled]
    require(values["score_positions"].tolist() == selected, "Scored positions differ from plan")
    require(
        record["checkpoint"] == context["checkpoint"] == capture.digest(plan["checkpoints"]["A"]["files"])
        and record["policy_version"] == context["policy_version"] == 0,
        "Checkpoint/policy differs from plan",
    )
    require(
        context["plan"] == capture.digest(plan) and context["phase"] == "fixed", "Forward context differs from plan"
    )
    for key in ("repeat_id", "request_id", "case_id", "arm", "rank", "label"):
        require(context[key] == expected[key], "Forward context belongs to another repeat")
    journal_path = Path(root) / "journals" / f"fixed.{record['engine']}.{record['engine']}-{record['rank']}.jsonl"
    require(Path(record["journal"]).resolve() == journal_path.resolve(), "Forward journal belongs to another engine")
    start = validate_journal(journal_path, plan, context)
    for key in ("request_id", "repeat_id", "case_id"):
        require(start["payload"][key] == record[key], "Start receipt belongs to another request")
    events = [json.loads(line) for line in journal_path.read_text().splitlines()]
    end = next(e for e in events if e["event"] == "forward_end" and e["payload"]["start_sequence"] == start["sequence"])
    scored = [e for e in events if e["event"] == "scored" and start["sequence"] < e["sequence"] < end["sequence"]]
    require(
        len(scored) == 1 and scored[0]["payload"]["scores"] == record["raw_prompt_scores"],
        "Scores lack matching completed request",
    )
    actual = torch.tensor([record["raw_prompt_scores"][i] for i in selected], dtype=torch.float64)
    require(torch.equal(values["logprobs"], actual), "Retained logprobs differ from scoring receipt")
    for path, expected_hash in record.get("evidence_sha256", {}).items():
        require(Path(path).resolve().is_relative_to(Path(root).resolve()), "Evidence is outside owned diagnostic")
        require(capture.file_digest(path) == expected_hash, "Retained evidence changed")
    if record["engine"] == "sampler":
        require(
            record["cache_reset"] == context["cache_reset"] == {"repeat_id": record["repeat_id"], "acknowledged": True},
            "Sampler cache reset differs",
        )
        loaded = next(e for e in events if e["event"] == "loaded")["payload"]["workers"]
        bound = [
            e for e in events if e["event"] == "worker_bound" and start["sequence"] < e["sequence"] < end["sequence"]
        ]
        ended = [
            e for e in events if e["event"] == "worker_ended" and start["sequence"] < e["sequence"] < end["sequence"]
        ]
        require(len(bound) == len(ended) == 1, "Missing worker lifecycle joins")
        require_worker_joins(bound[0]["payload"]["workers"], loaded, context)
        ack = require_worker_joins(ended[0]["payload"]["workers"], loaded, context)
        require(ack["wrapper_restored"] is True, "Unrestored worker wrapper")
        require(record["settings"]["loaded"] == loaded[0], "Normalized record changed loaded runtime")
    return True


def collect(root, *, context_control=original_context_control):
    from prime_rl.utils.matched_attention_probe import assess_whole_forward_controls, compare_forward_repeats

    root = Path(root).resolve()
    plan = verify_prepared(root)
    require(
        context_control is original_context_control or plan["simulation"] is True,
        "Injected context control is simulation only",
    )
    expected = {r["repeat_id"] for engine in ("trainer", "sampler") for r in schedule(plan, engine)}
    paths = list((root / "forwards").glob("*/record.json"))
    records = {load_forward(path)["repeat_id"]: load_forward(path) for path in paths}
    require(len(paths) == len(records) and set(records) == expected, "Missing, unexpected or duplicate full forwards")
    require(read(root / "sampler-shutdown.json")["engine_context_exited"] is True, "Sampler engine shutdown incomplete")
    closed = read(root / "sampler-records.json")
    require(closed["closed"] is True, "Sampler worker close incomplete")
    events = validate_chronology(plan, root / "journals" / "fixed.sampler.sampler-0.jsonl", schedule(plan, "sampler"))
    require(events[-1]["event"] == "closed", "Final rollback not followed by close")
    for rank in plan["trainer_ranks"]:
        validate_chronology(
            plan,
            root / "journals" / f"fixed.trainer.trainer-{rank}.jsonl",
            [r for r in schedule(plan, "trainer") if r["rank"] == rank],
        )
    result = {
        "schema_version": 1,
        "kind": "prime_rl_matched_attention_result",
        "plan": capture.digest(plan),
        "simulation": plan["simulation"],
        "runtime_qualified": False,
        "ordinary_rl_qualified": False,
        "original_parity_unchanged": True,
        "original_plan_sha256": plan["original_plan_sha256"],
        "original_fixed_tolerance": plan["phases"]["fixed"]["tolerance"],
        "cases": {},
    }
    for engine in ("trainer", "sampler"):
        for expected_row in schedule(plan, engine):
            validate_forward_receipts(plan, root, expected_row, records[expected_row["repeat_id"]])
    for case in ASSIGNMENTS:

        def item(label):
            row = records[f"{plan['session']}.{case}.{label}"]
            require(
                row["simulation"] == plan["simulation"]
                and row["session"] == plan["session"]
                and row["case_id"] == case,
                "Forward identity changed",
            )
            return row

        trainers = [item("T1"), item("T2")]
        trainer_repeat = compare_forward_repeats(*trainers)
        controls = assess_whole_forward_controls(
            native=[item("N1"), item("N2")],
            shadow=[item("A1"), item("A2"), item("A3")],
            matched=[item("B1"), item("B2")],
        )
        effects = {}
        for other in ("A1", "T1"):
            effects["B1_minus_" + other] = {
                key: difference_metrics(item(other)["tensors"][key], item("B1")["tensors"][key])
                for key in ("layer1_input", "norm_output", "logprobs")
            }
        result["cases"][case] = {
            "trainer_repeat": trainer_repeat,
            "sampler_controls": controls,
            "effects": effects,
            "fixed_score_checks": {
                label: fixed_score_check(
                    item("T1")["tensors"]["logprobs"],
                    item(label)["tensors"]["logprobs"],
                    plan["phases"]["fixed"]["tolerance"],
                )
                for label in ("N1", "A1", "B1")
            },
            "trainer_context_control": context_control(plan, root, trainers[0]),
            "sampler_context_control": context_control(plan, root, item("N1")),
        }
    stable = all(
        row["trainer_repeat"]["byte_exact"] and row["sampler_controls"]["attribution_allowed"]
        for row in result["cases"].values()
    )
    result["status"] = "controls_stable" if stable else "controls_failed"
    result["original_pipeline_interpretation_qualified"] = stable and all(
        row[key]["interpretation_qualified"]
        for row in result["cases"].values()
        for key in ("trainer_context_control", "sampler_context_control")
    )
    result["scope"] = (
        "Fixed-forward diagnostic only; no repaired parity gate, native backward, optimizer or release qualification"
    )
    write_json(root / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "trainer", "sampler", "collect"))
    parser.add_argument("--request", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(
        not any(os.environ.get(k) for k in ("PRIME_RL_PARITY_PLAN", "PRIME_RL_PARITY_OUTPUT", "PRIME_RL_PARITY_PHASE")),
        "Refuse inherited ordinary parity activation",
    )
    if args.mode == "prepare":
        require(args.request is not None, "Prepare requires --request")
        prepare(read(args.request), args.output)
    elif args.mode == "run":
        plan = verify_prepared(args.output)
        run(read(args.output / "request.json"), args.output, plan)
        collect(args.output)
    elif args.mode == "trainer":
        trainer_main(args.output)
    elif args.mode == "sampler":
        sampler_main(args.output)
    else:
        collect(args.output)


if __name__ == "__main__":
    main()
