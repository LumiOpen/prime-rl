"""Opt-in environment qualification journals; never used by ordinary training."""

import hashlib
import json
import os
import socket
import threading
from pathlib import Path

ENV = "PRIME_RL_PARITY_PLAN"
_SAMPLER = None


def require(value, message):
    if not value:
        raise ValueError("Parity capture: " + message)


def digest(value):
    return (
        "sha256:"
        + hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    )


def file_digest(path):
    with Path(path).open("rb") as source:
        return "sha256:" + hashlib.file_digest(source, "sha256").hexdigest()


def settings():
    name = os.environ.get(ENV)
    if not name:
        return None
    plan = json.loads(Path(name).read_text())
    require(plan["schema_version"] == 1 and plan["kind"] == "prime_rl_parity_plan", "unsupported plan")
    require(set(plan["phases"]) == {"fixed", "reloaded", "rollout"}, "require fixed/reloaded/rollout phases")
    for key in ("sampler_worker_ranks", "trainer_ranks"):
        require(
            plan[key]
            and all(type(rank) is int and rank >= 0 for rank in plan[key])
            and len(plan[key]) == len(set(plan[key])),
            "require distinct nonnegative ranks",
        )
    phase = os.environ["PRIME_RL_PARITY_PHASE"]
    require(phase in plan["phases"], "unknown phase")
    attention_layers(plan)
    return plan, phase


def verified_checkpoint(plan, phase, path):
    spec = plan["checkpoints"][plan["phases"][phase]["checkpoint"]]
    root = Path(path).resolve()
    require(root == Path(spec["directory"]).resolve(), "loaded path differs from checkpoint manifest")
    require(
        not any(p.suffix in (".bin", ".pt") for p in root.rglob("*")), "ambiguous non-safetensors weights unsupported"
    )
    require(
        spec["read_only"] is True
        and root.stat().st_mode & 0o222 == 0
        and all(p.stat().st_mode & 0o222 == 0 for p in root.rglob("*")),
        "require a checkpoint snapshot with read-only permission bits",
    )
    files = spec["files"]
    require(
        "config.json" in files and any(name.endswith(".safetensors") for name in files),
        "require config and safetensors checkpoint",
    )
    observed = {
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and (p.suffix == ".safetensors" or p.name in ("config.json", "model.safetensors.index.json"))
    }
    require(observed == set(files), "checkpoint manifest must enumerate all config/index/safetensors files")
    for name, expected in files.items():
        target = root / name
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "unsafe checkpoint member")
        require(file_digest(target) == expected, "checkpoint bytes differ: " + name)
    return digest(files)


def verify_tokenizer(plan, name):
    spec = plan["tokenizer_asset"]
    root = Path(name).resolve()
    require(root == Path(spec["directory"]).resolve(), "actual tokenizer path differs")
    require(spec["files"] and "tokenizer_config.json" in spec["files"], "tokenizer manifest missing config")
    for filename, expected in spec["files"].items():
        require(not Path(filename).is_absolute() and ".." not in Path(filename).parts, "unsafe tokenizer member")
        require(file_digest(root / filename) == expected, "tokenizer bytes differ")
    require(digest(spec["files"]) == plan["tokenizer"], "tokenizer identity differs from manifest")
    config = json.loads((root / "tokenizer_config.json").read_text())
    if (root / "chat_template.jinja").exists():
        require("chat_template.jinja" in spec["files"], "unmanifested template")
        template = (root / "chat_template.jinja").read_text()
    else:
        template = config["chat_template"]
    require(digest(template) == plan["chat_template"], "chat-template identity differs")


def worker_load_start(path, capture_phase=None, load_nonce=None):
    selected = settings()
    if selected is None:
        return None
    plan, phase = selected
    require(
        capture_phase is not None and isinstance(load_nonce, str) and load_nonce.startswith("sha256:"),
        "unjournaled worker load refused",
    )
    phase = capture_phase
    require(phase in plan["phases"], "unknown worker phase")
    return {"checkpoint": verified_checkpoint(plan, phase, path), "phase": phase, "load_nonce": load_nonce}


def worker_invalidate_capture(worker):
    previous = getattr(worker, "_prime_hidden_observer", None)
    worker._prime_hidden_observer = None
    if previous is not None:
        previous.close()
    worker._prime_parity_state = None


def validate_worker_runtime(worker, plan, *, require_eager=False):
    """Check actual worker settings without selecting a plan from environment."""
    require(type(worker.rank) is int, "worker must expose its actual global rank")
    config = worker.vllm_config
    verify_tokenizer(plan, config.model_config.tokenizer)
    require(
        config.parallel_config.data_parallel_size == 1 and config.parallel_config.pipeline_parallel_size == 1,
        "initial capture supports one DP/PP engine group",
    )
    require(
        not config.model_config.logits_processors
        and config.speculative_config is None
        and config.lora_config is None
        and config.kv_transfer_config is None,
        "custom processors/speculation/LoRA/KV transfer unsupported",
    )
    require(worker.load_config.load_format in ("auto", "safetensors"), "unsupported native weight load format")
    native = {
        "dtype": str(config.model_config.dtype),
        "quantization": config.model_config.quantization,
        "logprobs_mode": config.model_config.logprobs_mode,
        "tp_size": config.parallel_config.tensor_parallel_size,
        "prefix_caching": config.cache_config.enable_prefix_caching,
        "kv_cache_dtype": config.cache_config.cache_dtype,
        "enforce_eager": config.model_config.enforce_eager,
    }
    effective = plan["runtime"]["sampler"]["effective_config"]
    require(
        native["logprobs_mode"] in ("raw_logprobs", "processed_logprobs")
        and all(
            native[key] == effective[key]
            for key in ("dtype", "quantization", "tp_size", "prefix_caching", "kv_cache_dtype")
        )
        and native["tp_size"] == len(plan["sampler_worker_ranks"]),
        "native sampler runtime differs from reviewed plan",
    )
    if require_eager:
        require(native["enforce_eager"], "hidden-vector observation requires the reviewed eager sampler path")
        mode = getattr(getattr(config, "compilation_config", None), "mode", None)
        native["compilation_mode"] = getattr(mode, "value", mode)
        require(native["compilation_mode"] == 0, "hidden-vector observation requires sampler compilation mode NONE")
    if native["dtype"] == "torch.float32":
        from prime_rl.inference.hf_transformers_ops import fp32_sampler_runtime

        native["fp32_runtime"] = fp32_sampler_runtime(worker)
    return native


def worker_load_complete(worker, path, before):
    worker_invalidate_capture(worker)
    if before is None:
        return None
    plan, _ = settings()
    phase = before["phase"]
    require(
        verified_checkpoint(plan, phase, path) == before["checkpoint"], "checkpoint changed during native worker load"
    )
    native = validate_worker_runtime(worker, plan, require_eager=hidden_vectors_enabled(plan))
    worker._prime_parity_generation = getattr(worker, "_prime_parity_generation", 0) + 1
    result = {
        "kind": "prime_rl_parity_worker_loaded",
        "rank": worker.rank,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "checkpoint": before["checkpoint"],
        "policy_version": plan["phases"][phase]["policy_version"],
        "plan": digest(plan),
        "phase": phase,
        "load_completed": True,
        "native": native,
        "load_nonce": before["load_nonce"],
        "generation": worker._prime_parity_generation,
    }
    observer = None
    if hidden_vectors_enabled(plan):
        from prime_rl.utils.hidden_observer import HiddenObserver

        model = worker.model_runner.model
        model = getattr(model, "runnable", model)
        directory = (
            Path(os.environ["PRIME_RL_PARITY_OUTPUT"])
            / "hidden"
            / phase
            / f"sampler-{worker.rank}"
            / f"generation-{result['generation']}"
        )
        observer = HiddenObserver(
            model, directory, result, sampler=True, require_context=True, block0_positions=block0_positions(plan)
        )
        attach_attention_observer(model, observer, plan, phase, sampler=True)
    worker._prime_hidden_observer = observer
    worker._prime_parity_state = result
    return result


def hidden_vectors_enabled(plan):
    enabled = plan.get("capture_hidden_vectors", False)
    require(type(enabled) is bool, "capture_hidden_vectors must be boolean")
    return enabled


def attention_layers(plan):
    enabled = hidden_vectors_enabled(plan)
    layers = plan.get("capture_attention_layers", [])
    require(
        isinstance(layers, list)
        and all(type(i) is int and i in (0, 1) for i in layers)
        and len(layers) == len(set(layers)),
        "capture_attention_layers must select distinct layers from [0, 1]",
    )
    require(not layers or enabled, "attention observation also requires capture_hidden_vectors")
    return layers


def block0_positions(plan):
    positions = plan.get("capture_block0_positions", [])
    require(
        isinstance(positions, list)
        and all(type(position) is int and position >= 0 for position in positions)
        and len(set(positions)) == len(positions),
        "capture_block0_positions requires distinct nonnegative integer positions",
    )
    require(
        not positions or hidden_vectors_enabled(plan), "Block-zero observation also requires capture_hidden_vectors"
    )
    require(
        not positions or not attention_layers(plan),
        "Block-zero observation excludes the separate attention operand observer",
    )
    return positions


def attach_attention_observer(model, hidden, plan, phase, *, sampler=False):
    layers = attention_layers(plan)
    if not layers or phase != "fixed":
        return
    from prime_rl.utils.attention_observer import AttentionObserver

    try:
        hidden.attention_observer = AttentionObserver(model, hidden, layers, sampler=sampler)
    except Exception:
        hidden.close()
        raise


def worker_state(worker):
    require(
        settings() is not None and getattr(worker, "_prime_parity_state", None) is not None,
        "worker has no acknowledged qualification load",
    )
    return dict(worker._prime_parity_state)


def worker_hidden_context(worker, context, clear=False):
    require(type(clear) is bool, "hidden context clear flag must be boolean")
    state = worker_state(worker)
    observer = getattr(worker, "_prime_hidden_observer", None)
    require(observer is not None, "worker has no hidden observer")
    require(
        all(context.get(key) == state[key] for key in ("phase", "checkpoint", "policy_version", "plan")),
        "hidden context differs from acknowledged load",
    )
    if clear:
        observer.clear_context(context["forward_start_receipt"])
    else:
        observer.set_context(context)
    return {"rank": worker.rank, "generation": state["generation"], "forward_context": observer.context}


def forward_observation_context(journal, **details):
    require(journal.active and journal.active["event"] == "forward_start", "hidden observation needs active forward")
    return {
        "forward_start_receipt": journal.active["receipt"],
        "forward_start_sequence": journal.active["sequence"],
        "plan": digest(journal.plan),
        "phase": journal.phase,
        "checkpoint": journal.ack["payload"]["checkpoint"],
        "policy_version": journal.spec["policy_version"],
        **details,
    }


async def sampler_hidden_context(engine, journal, *, clear=False):
    if not hidden_vectors_enabled(journal.plan):
        return
    context = journal._hidden_context
    observed = await engine.collective_rpc("parity_hidden_context", args=(context, clear))
    expected = [
        {"rank": worker["rank"], "generation": worker["generation"], "forward_context": None if clear else context}
        for worker in journal.ack["payload"]["workers"]
    ]
    require(
        sorted(observed, key=lambda item: item["rank"]) == sorted(expected, key=lambda item: item["rank"]),
        "not all sampler workers acknowledged the same hidden context",
    )
    journal.emit("hidden_context_cleared" if clear else "hidden_context_bound", {"workers": observed})
    if clear:
        require(journal._hidden_context is context, "sampler hidden context changed during cleanup")
        journal._hidden_context = None


async def sampler_cleanup(engine, journal):
    if journal is not None and getattr(journal, "_hidden_context", None) is not None:
        already_failed = journal.failed
        try:
            await sampler_hidden_context(engine, journal, clear=True)
        except BaseException as error:
            journal.fail(error)
            if not already_failed:
                raise


class Journal:
    def __init__(self, plan, phase, role, engine, prior_phase=None, *, root=None):
        self.plan, self.phase, self.role, self.engine = plan, phase, role, engine
        self.pid = os.getpid()
        self.spec = plan["phases"][phase]
        self.sequence, self.previous, self.ack, self.active = 0, None, None, None
        self.failed = False
        self.lock = threading.Lock()
        root = Path(os.environ["PRIME_RL_PARITY_OUTPUT"] if root is None else root)
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / f"{phase}.{role}.{engine}.jsonl"
        self.file = self.path.open("x", encoding="utf-8")
        self.emit(
            "opened",
            {
                "plan": digest(plan),
                "phase": phase,
                "role": role,
                "engine_id": engine,
                "simulation": plan["simulation"],
                "capture_code": file_digest(__file__),
                "host": socket.gethostname(),
                "pid": self.pid,
                "prior_phase": prior_phase,
            },
        )

    def emit(self, event, payload):
        self.sequence += 1
        record = {
            "schema_version": 1,
            "sequence": self.sequence,
            "previous": self.previous,
            "event": event,
            "payload": payload,
        }
        record = json.loads(json.dumps(record, allow_nan=False))
        record["receipt"] = digest(record)
        self.file.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        self.file.flush()
        os.fsync(self.file.fileno())
        self.previous = record["receipt"]
        return record

    def begin(self, operation, payload):
        with self.lock:
            require(
                not self.failed and self.active is None and getattr(self, "_hidden_context", None) is None,
                "concurrent or previously failed operation; use an isolated process",
            )
            self.active = self.emit(operation + "_start", payload)
            return self.active

    def loaded(self, checkpoint, payload):
        require(self.active and self.active["event"] == "load_start", "load completion without start")
        self.ack = self.emit(
            "loaded", {"checkpoint": checkpoint, "policy_version": self.spec["policy_version"], **payload}
        )
        self.active = None
        return self.ack

    def start_forward(self, payload):
        require(self.ack is not None, "explicit native load and cache acknowledgment required before probes")
        return self.begin(
            "forward",
            {
                "checkpoint": self.ack["payload"]["checkpoint"],
                "policy_version": self.ack["payload"]["policy_version"],
                "ack_sequence": self.ack["sequence"],
                **payload,
            },
        )

    def end_forward(self):
        require(self.active and self.active["event"] == "forward_start", "forward completion without start")
        start = self.active
        end = self.emit(
            "forward_end",
            {
                "checkpoint": self.ack["payload"]["checkpoint"],
                "policy_version": self.ack["payload"]["policy_version"],
                "start_sequence": start["sequence"],
            },
        )
        self.active = None
        context = {
            "forward_checkpoint": start["payload"]["checkpoint"],
            "version_start": start["payload"]["policy_version"],
            "version_end": end["payload"]["policy_version"],
            "ack_sequence": start["payload"]["ack_sequence"],
            "sequence_start": start["sequence"],
            "sequence_end": end["sequence"],
        }
        self.last_context = context
        return context

    def fail(self, error):
        self.failed = True
        self.emit("failed", {"error": str(error), "operation": None if self.active is None else self.active["event"]})


def sampler():
    global _SAMPLER
    selected = settings()
    if selected is None:
        return None
    if _SAMPLER is None:
        plan, phase = selected
        _SAMPLER = Journal(plan, phase, "sampler", "sampler-0")
    return _SAMPLER


async def reload_sampler(engine, path, capture_phase=None):
    global _SAMPLER
    journal = sampler()
    if journal is None:
        await engine.collective_rpc("update_weights_from_path", args=(path,))
        return
    if capture_phase is not None and capture_phase != journal.phase:
        require(
            not journal.failed and journal.active is None and capture_phase in journal.plan["phases"],
            "invalid phase transition",
        )
        previous = {"phase": journal.phase, "receipt": journal.previous}
        successor = Journal(journal.plan, capture_phase, "sampler", "sampler-0", prior_phase=previous)
        journal.emit("phase_closed", {"next_phase": capture_phase, "receipt": previous["receipt"]})
        journal.file.close()
        journal = _SAMPLER = successor
    require(journal.ack is None, "this phase already acknowledged a load")
    journal.begin("load", {"path": path})
    try:
        checkpoint = verified_checkpoint(journal.plan, journal.phase, path)
        completions = await engine.collective_rpc(
            "update_weights_from_path", args=(path, journal.phase, journal.active["receipt"])
        )
        expected = journal.plan["sampler_worker_ranks"]
        require(
            isinstance(completions, list) and len(completions) == len(expected), "missing per-worker load completions"
        )
        require(sorted(item["rank"] for item in completions) == sorted(expected), "worker load rank set differs")
        for item in completions:
            require(
                item["kind"] == "prime_rl_parity_worker_loaded"
                and item["load_completed"] is True
                and item["checkpoint"] == checkpoint
                and item["policy_version"] == journal.spec["policy_version"]
                and item["plan"] == digest(journal.plan)
                and item["phase"] == journal.phase
                and item["load_nonce"] == journal.active["receipt"],
                "worker completion does not bind this load",
            )
        require(
            all(item["native"] == completions[0]["native"] for item in completions),
            "workers disagree on native runtime",
        )
        cleared = await engine.reset_prefix_cache(reset_running_requests=False, reset_connector=True)
        require(cleared is True, "vLLM did not acknowledge cache invalidation")
        journal.loaded(checkpoint, {"workers": completions, "cache_reset": True})
    except BaseException as error:
        journal.fail(error)
        raise


def sampling_snapshot(params):
    keys = (
        "temperature",
        "top_k",
        "top_p",
        "min_p",
        "repetition_penalty",
        "frequency_penalty",
        "presence_penalty",
        "min_tokens",
        "logit_bias",
        "allowed_token_ids",
        "bad_words",
        "structured_outputs",
        "extra_args",
        "thinking_token_budget",
        "repetition_detection",
        "n",
        "logprobs",
        "prompt_logprobs",
        "max_tokens",
        "seed",
        "stop",
        "stop_token_ids",
        "ignore_eos",
        "logprob_token_ids",
    )
    observed = {key: getattr(params, key) for key in keys}
    require(observed["temperature"] == 1.0, "initial native capture supports temperature 1 only")
    require(
        observed["top_k"] in (0, -1)
        and observed["top_p"] == 1
        and observed["min_p"] == 0
        and observed["repetition_penalty"] == 1
        and observed["frequency_penalty"] == observed["presence_penalty"] == 0
        and observed["min_tokens"] == 0
        and observed["n"] == 1,
        "warped or multi-output sampling unsupported",
    )
    require(
        all(
            not observed[key]
            for key in (
                "logit_bias",
                "allowed_token_ids",
                "bad_words",
                "structured_outputs",
                "extra_args",
                "thinking_token_budget",
                "repetition_detection",
                "stop",
                "logprob_token_ids",
            )
        ),
        "custom processors, text stopping or restricted score outputs unsupported",
    )
    return observed


async def sampler_begin(engine, request, raw_request, params, lora):
    journal = sampler()
    if journal is None:
        return None
    require(
        not request.stream and not request.features and lora is None and request.kv_transfer_params is None,
        "initial capture requires nonstream text requests without adapters or KV transfer",
    )
    require(raw_request is not None, "probe HTTP headers required")
    case = raw_request.headers.get("x-prime-parity-case")
    cases = {probe["case_id"]: probe for probe in journal.spec["probes"]}
    require(
        case in cases and request.token_ids == cases[case]["prompt_token_ids"], "request differs from planned probe"
    )
    observed = sampling_snapshot(params)
    require(
        (journal.spec["mode"] == "fixed_score" and observed["prompt_logprobs"] is not None)
        or (journal.spec["mode"] == "rollout" and observed["logprobs"] is not None),
        "native logprobs were not requested",
    )
    journal.start_forward(
        {"case_id": case, "token_ids": request.token_ids, "sampling_params": observed, "mode": journal.spec["mode"]}
    )
    await observe_workers(engine, journal, "worker_state_start")
    if hidden_vectors_enabled(journal.plan):
        journal._hidden_context = forward_observation_context(journal, case_id=case, mode=journal.spec["mode"])
        try:
            await sampler_hidden_context(engine, journal)
        except BaseException as error:
            journal.fail(error)
            await sampler_cleanup(engine, journal)
            raise
    return journal


async def observe_workers(engine, journal, event, *, output_tokens=None):
    try:
        observed = await engine.collective_rpc("parity_weight_state", args=())
        require(
            sorted(observed, key=lambda x: x["rank"])
            == sorted(journal.ack["payload"]["workers"], key=lambda x: x["rank"]),
            "worker weights changed outside this acknowledged load",
        )
        journal.emit(event, {"workers": observed})
        from prime_rl.utils.shared_fa2_parity import observe

        await observe(engine, journal, event, output_tokens=output_tokens)
    except BaseException as error:
        journal.fail(error)
        raise


def selected_logprobs(tokens, scores):
    require(scores is not None and len(tokens) == len(scores), "native token/logprob lengths differ")
    result = []
    for index, (token, candidates) in enumerate(zip(tokens, scores, strict=True)):
        if candidates is None:
            require(index == 0, "missing native logprob entry")
            result.append(None)
        else:
            require(token in candidates, "native logprobs omit selected token")
            result.append(float(candidates[token].logprob))
    return result


async def sampler_complete(engine, journal, output):
    require(output is not None and output.finished and len(output.outputs) == 1, "incomplete native request output")
    start = journal.active
    prompt = list(output.prompt_token_ids)
    require(prompt == start["payload"]["token_ids"], "native prompt tokens changed")
    if journal.spec["mode"] == "fixed_score":
        tokens, scores = prompt, selected_logprobs(prompt, output.prompt_logprobs)
    else:
        completion = output.outputs[0]
        require(completion.token_ids, "empty native rollout")
        tokens = prompt + list(completion.token_ids)
        scores = [None] * len(prompt) + selected_logprobs(completion.token_ids, completion.logprobs)
    await observe_workers(engine, journal, "worker_state_end", output_tokens=tokens)
    context = journal.end_forward()
    journal.emit(
        "sampler_record",
        {
            "case_id": start["payload"]["case_id"],
            "token_ids": tokens,
            "logprobs": scores,
            "weight_context": context,
            "request_receipt": start["receipt"],
            "sampling_params": start["payload"]["sampling_params"],
        },
    )


def trainer_start(config, world):
    selected = settings()
    if selected is None:
        return None
    plan, phase = selected
    require(
        config.max_concurrent_runs == 1
        and config.max_steps == 1
        and config.enable_token_export
        and config.optim.lr == 0
        and config.model.cp == 1
        and not config.model.lora
        and not config.model.debug.random_init
        and config.weight_broadcast.type == "filesystem"
        and (not config.ckpt or config.ckpt.resume_step is None),
        "capture requires one native lr=0 step, token export, no resume/LoRA/multi-run",
    )
    verify_tokenizer(plan, config.tokenizer.name)
    journal = Journal(plan, phase, "trainer", f"trainer-{world.rank}")
    checkpoint = verified_checkpoint(plan, phase, config.model.name)
    journal.begin(
        "load",
        {
            "checkpoint": checkpoint,
            "path": str(config.model.name),
            "native_config": config.model_dump(mode="json"),
            "rank": world.rank,
        },
    )
    return journal


def trainer_loaded(journal, config, model):
    if journal is None:
        return
    if getattr(config.model, "compute_dtype", "bfloat16") == "float32":
        from prime_rl.inference.hf_transformers_ops import fp32_trainer_runtime

        model._prime_fp32_runtime = fp32_trainer_runtime(model)
    if hidden_vectors_enabled(journal.plan):
        require(config.model.compile is None, "hidden-vector observation requires the reviewed uncompiled trainer path")
    checkpoint = verified_checkpoint(journal.plan, journal.phase, config.model.name)
    require(checkpoint == journal.active["payload"]["checkpoint"], "checkpoint changed during trainer load")
    journal.loaded(
        checkpoint,
        {
            "native_load_completed": True,
            "cache_reset": None,
            "model_class": type(model).__module__ + "." + type(model).__qualname__,
            "native_model_config": {k: v for k, v in config.model_dump(mode="json")["model"].items() if k != "name"},
            **(
                {"fp32_runtime": model._prime_fp32_runtime}
                if getattr(config.model, "compute_dtype", "bfloat16") == "float32"
                else {}
            ),
        },
    )
    from prime_rl.utils.shared_fa2_parity import trainer_provider

    trainer_provider(journal, config, model)
    if hidden_vectors_enabled(journal.plan):
        from prime_rl.utils.hidden_observer import HiddenObserver

        directory = Path(os.environ["PRIME_RL_PARITY_OUTPUT"]) / "hidden" / journal.phase / journal.engine
        journal._hidden_observer = HiddenObserver(
            model,
            directory,
            {
                "plan": digest(journal.plan),
                "phase": journal.phase,
                "checkpoint": checkpoint,
                "engine_id": journal.engine,
                "policy_version": journal.spec["policy_version"],
                "loaded_receipt": journal.ack["receipt"],
            },
            require_context=True,
            block0_positions=block0_positions(journal.plan),
        )

        attach_attention_observer(model, journal._hidden_observer, journal.plan, journal.phase)


def trainer_forward_start(journal, step, micro_step, sequence_lengths):
    if journal is not None:
        require(len(sequence_lengths) == 1, "packed multi-sequence probes unsupported by initial capture")
        journal.start_forward({"step": step, "micro_step": micro_step, "sequence_lengths": sequence_lengths})
        from prime_rl.utils.parity_blas import observe_trainer

        observe_trainer(journal, "forward_start")
        observer = getattr(journal, "_hidden_observer", None)
        if observer is not None:
            observer.set_context(forward_observation_context(journal, step=step, micro_step=micro_step))


def trainer_forward_end(journal):
    if journal is None:
        return None
    require(journal.active and journal.active["event"] == "forward_start", "forward completion without start")
    from prime_rl.utils.parity_blas import observe_trainer

    observe_trainer(journal, "forward_end")
    observer = getattr(journal, "_hidden_observer", None)
    if observer is not None:
        observer.clear_context(journal.active["receipt"])
    return journal.end_forward()


def trainer_optimizer(journal, optimizer):
    if journal is not None:
        from prime_rl.utils.parity_blas import observe_trainer

        observe_trainer(journal, "optimizer_start")
        require(
            all(group["lr"] == 0 for group in optimizer.param_groups), "optimizer learning rate changed during capture"
        )
        journal.emit(
            "optimizer_step_lr_zero",
            {
                "learning_rates": [group["lr"] for group in optimizer.param_groups],
                "note": "native optimizer still executes; captures precede the step",
            },
        )


def trainer_export(journal, record, context, temperatures):
    require(
        journal.active is None and context == journal.last_context,
        "export must bind the latest completed trainer forward",
    )
    journal.emit("trainer_record", {"export": record, "weight_context": context, "temperatures": temperatures})


def trainer_optimizer_complete(journal, optimizer):
    if journal is not None:
        from prime_rl.utils.parity_blas import observe_trainer

        observe_trainer(journal, "optimizer_complete")
        require(
            all(group["lr"] == 0 for group in optimizer.param_groups), "optimizer learning rate changed during step"
        )
        journal.emit("optimizer_step_completed", {"learning_rate": 0, "captures_precede_step": True})
