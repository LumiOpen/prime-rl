"""Optional receipts for ordinary filesystem RL; no parity or optimizer controls."""

import hashlib
import json
import logging
import math
import os
import socket
import struct
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

ENV = "PRIME_RL_OBSERVATION_DIR"
ID_ENV = "PRIME_RL_OBSERVATION_ID"
_lock = threading.Lock()
_writer = None


class ObservationError(RuntimeError):
    """A required audit failed; ordinary observation never raises this."""


def enabled():
    return bool(os.environ.get(ENV))


def prepared_worker_identity():
    """Attribute a trainer process to its owning prepared worker without changing training."""
    value = os.environ.get("PRIME_RL_PREPARED_WORKER")
    if value is None:
        return None
    worker = json.loads(value)
    return {
        **worker,
        "local_rank": int(os.environ["LOCAL_RANK"]),
        "local_world_size": int(os.environ["LOCAL_WORLD_SIZE"]),
        "pid_start_ticks": int(Path("/proc/self/stat").read_text().rsplit(") ", 1)[1].split()[19]),
    }


def require_request_consistency_observation():
    if not enabled() or os.environ.get("PRIME_RL_OBSERVATION_REQUIRED") != "1":
        raise ObservationError("request_drain requires PRIME_RL_OBSERVATION_DIR and PRIME_RL_OBSERVATION_REQUIRED=1")
    try:
        uuid.UUID(os.environ[ID_ENV])
    except (KeyError, ValueError) as error:
        raise ObservationError("request_drain requires a fresh PRIME_RL_OBSERVATION_ID UUID") from error


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_identity(path):
    """Pin one observed artifact or source module without retaining stat metadata."""
    path = Path(path).resolve()
    before = path.stat()
    with path.open("rb") as stream:
        content_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    if identity(path.stat()) != identity(before):
        raise ValueError(f"File changed while hashing: {path}")
    return {"path": str(path), "sha256": content_sha256, "bytes": before.st_size}


def emit(event, *, _durable=False, **payload):
    """One exclusively created journal per process/directory, serialized across threads."""
    global _writer
    root = Path(os.environ[ENV]).resolve()
    observation_id = str(uuid.UUID(os.environ[ID_ENV]))
    with _lock:
        key = (os.getpid(), str(root))
        if _writer is None or _writer[0] != key:
            if _writer is not None:
                _writer[1].close()
            root.mkdir(parents=True, exist_ok=True)
            path = root / f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex}.jsonl"
            stream = path.open("x", encoding="utf-8")
            _writer = [key, stream, 0, None]
        row = {
            "schema_version": 1,
            "observation_id": observation_id,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "sequence": _writer[2],
            "monotonic_ns": time.monotonic_ns(),
            "time_ns": time.time_ns(),
            "previous": _writer[3],
            "event": event,
            "payload": payload,
        }
        row["receipt"] = digest(row)
        try:
            _writer[1].write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            _writer[1].flush()
            if _durable:
                os.fsync(_writer[1].fileno())
                directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
        except BaseException:
            _writer[1].close()
            raise
        _writer[2] += 1
        _writer[3] = row["receipt"]
        return row["receipt"]


def audit(action):
    if not enabled():
        return None
    try:
        return action()
    except Exception as error:
        if os.environ.get("PRIME_RL_OBSERVATION_REQUIRED") == "1":
            raise ObservationError(f"RL observation incomplete: {error}") from error
        logging.getLogger(__name__).warning("RL observation incomplete: %s: %s", type(error).__name__, error)
        return None


def checkpoint_manifest(path):
    """Hash every local safetensors shard, index and config; never hash optimizer state."""
    root = Path(path).resolve()
    files = sorted(
        p
        for p in root.iterdir()
        if p.suffix == ".safetensors" or p.name in {"config.json", "model.safetensors.index.json"}
    )
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("observation requires a local safetensors checkpoint")
    result = {}
    for path in files:
        before = path.stat()
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        after = path.stat()
        identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        if identity(before) != identity(after):
            raise ValueError("checkpoint changed while hashing")
        result[path.name] = {"sha256": sha, "bytes": after.st_size, "stat": identity(after)}
    return {
        "directory": str(root),
        "files": result,
        "content_sha256": digest({k: {"sha256": v["sha256"], "bytes": v["bytes"]} for k, v in result.items()}),
    }


def unchanged_manifest(manifest):
    after = checkpoint_manifest(manifest["directory"])
    if set(after["files"]) != set(manifest["files"]):
        raise ValueError("checkpoint file set changed during weight load")
    if after["content_sha256"] != manifest["content_sha256"]:
        raise ValueError("checkpoint bytes changed during weight load")


def parameter_sample(model):
    """Deterministic 17-value samples per parameter; not a full-weight checksum."""
    import torch

    rows = []
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            tensor = parameter.detach()
            if not tensor.numel():
                continue
            indices = sorted({i * (tensor.numel() - 1) // 16 for i in range(17)})
            coordinates = []
            for axis, width in enumerate(tensor.shape):
                stride = math.prod(tensor.shape[axis + 1 :])
                coordinates.append(torch.tensor([(index // stride) % width for index in indices], device=tensor.device))
            selected = tensor[tuple(coordinates)] if coordinates else tensor.reshape(1)
            values = selected.float().cpu().tolist()
            rows.append(
                {
                    "name": name,
                    "shape": list(parameter.shape),
                    "dtype": str(parameter.dtype),
                    "indices": indices,
                    "values": values,
                }
            )
    if not rows:
        raise ValueError("no model parameters available for observation")
    return {
        "sha256": digest(rows),
        "parameters": len(rows),
        "values": sum(len(r["values"]) for r in rows),
        "scope": "17 evenly spaced values per parameter, converted to float32",
    }


def worker_state(worker):
    """Read the last completed load generation; establish initial state on first request."""
    config = worker.vllm_config
    if config.parallel_config.data_parallel_size != 1 or config.parallel_config.pipeline_parallel_size != 1:
        raise ValueError("observation requires DP1 and PP1")
    if config.lora_config or config.speculative_config or config.kv_transfer_config:
        raise ValueError("observation does not support LoRA, speculation or KV transfer")
    state = getattr(worker, "_prime_rl_observation", None)
    if state is None:
        model = getattr(worker.model_runner.model, "runnable", worker.model_runner.model)
        state = {
            "rank": worker.rank,
            "tensor_parallel_size": config.parallel_config.tensor_parallel_size,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "generation": 0,
            "checkpoint": checkpoint_manifest(worker.model_runner.model_config.model),
            "parameter_sample": parameter_sample(model),
            "origin": "initial_model_observed",
        }
        state["receipt"] = emit("worker_initial_state", **state)
        worker._prime_rl_observation = state
    if state.get("incomplete_load"):
        raise ValueError("worker has an incomplete observed load")
    return state


@contextmanager
def observe_reload(worker, path, model):
    def begin():
        previous = worker_state(worker)
        manifest = checkpoint_manifest(path)
        before = parameter_sample(model)
        nonce = uuid.uuid4().hex
        emit(
            "worker_load_started",
            rank=worker.rank,
            nonce=nonce,
            previous=previous,
            checkpoint=manifest,
            parameter_sample=before,
        )
        worker._prime_rl_observation = {**previous, "incomplete_load": True}
        return previous, manifest, before, nonce

    context = audit(begin)
    if enabled():
        worker._prime_rl_observation = {"incomplete_load": True}
    try:
        yield
    except BaseException as error:
        audit(
            lambda error=error: emit(
                "worker_load_failed",
                rank=worker.rank,
                error=type(error).__name__,
                nonce=None if context is None else context[3],
            )
        )
        raise
    if context is not None:

        def complete():
            previous, manifest, before, nonce = context
            unchanged_manifest(manifest)
            after = parameter_sample(model)
            state = {
                "rank": worker.rank,
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "tensor_parallel_size": previous["tensor_parallel_size"],
                "generation": previous["generation"] + 1,
                "checkpoint": manifest,
                "parameter_sample": after,
                "origin": "native_filesystem_load_completed",
                "source_rehashed_after_load": True,
            }
            state["receipt"] = emit(
                "worker_load_completed",
                **state,
                nonce=nonce,
                sampled_change="observed" if before != after else "inconclusive",
            )
            worker._prime_rl_observation = state

        audit(complete)


def sample_identity(token_ids, mask, logprobs):
    if len(token_ids) != len(mask) or len(mask) != len(logprobs):
        raise ValueError("invalid observed sample columns")
    if any(type(value) not in (bool, int) or value not in (0, 1) for value in mask):
        raise ValueError("observation requires boolean or 0/1 masks")
    mask = [bool(value) for value in mask]
    selected = [float(value) for use, value in zip(mask, logprobs, strict=True) if use]
    if not all(math.isfinite(value) for value in selected):
        raise ValueError("nonfinite sampled log probability")
    result = {
        "tokens_mask_sha256": digest([token_ids, mask]),
        "sample_sha256": digest([token_ids, mask, [struct.pack("!f", value).hex() for value in selected]]),
        "tokens": len(token_ids),
        "supervised_tokens": sum(mask),
        "supported": any(mask),
        "unsupported_reason": None if any(mask) else "no supervised tokens",
    }
    spans = []
    start = None
    for end, sampled in enumerate([*mask, False]):
        if sampled and start is None:
            start = end
        elif not sampled and start is not None:
            spans.append(
                {
                    "start": start,
                    "end": end,
                    "sample_sha256": digest(
                        [
                            token_ids[:end],
                            [False] * start + [True] * (end - start),
                            [struct.pack("!f", float(value)).hex() for value in logprobs[start:end]],
                        ]
                    ),
                }
            )
            start = None
    result["sampling_spans"] = spans
    return result


def observe_prepared_sample(source, token_ids, mask, logprobs, seq_len):
    def record():
        if source.mm_kwargs is not None or source.mm_token_type_ids is not None:
            raise ValueError("observation supports text-only sample preparation")
        end = min(len(source.token_ids), seq_len)
        original = sample_identity(source.token_ids, source.mask, source.logprobs)
        prepared = sample_identity(token_ids, mask, logprobs)
        prefix = sample_identity(source.token_ids[:end], source.mask[:end], source.logprobs[:end])
        if prefix != prepared:
            raise ValueError("trainer sample preparation differs from its exact configured prefix")
        emit("training_sample_prepared", source=original, prepared=prepared, seq_len=seq_len)

    audit(record)


def observe_batch(event, buffer, path):
    def record():
        import msgspec

        from prime_rl.transport.types import TrainingBatch

        batch = msgspec.msgpack.decode(buffer, type=TrainingBatch)
        emit(
            event,
            path=str(Path(path).resolve()),
            run_directory=str(Path(path).resolve().parents[2]),
            step=batch.step,
            wire_sha256=hashlib.sha256(buffer).hexdigest(),
            samples=[sample_identity(s.token_ids, s.mask, s.logprobs) for s in batch.examples],
        )

    audit(record)


def observe_broadcast(path, run_directory, step, run_id):
    audit(
        lambda: emit(
            "trainer_broadcast",
            checkpoint=checkpoint_manifest(path),
            run_directory=str(Path(run_directory).resolve()),
            step=step,
            run_id=run_id,
        )
    )


def observe_export(record):
    audit(
        lambda: emit(
            "trainer_tokens",
            step=record["step"],
            export_step=record["export_step"],
            rank=record["rank"],
            micro_step=record["micro_step"],
            export_sequence_idx=record["export_sequence_idx"],
            run_id=record.get("run_id"),
            sample=sample_identity(record["token_ids"], record["loss_mask"], record["inference_logprobs"]),
        )
    )


def validate_workers(workers):
    if not workers or any(w is None for w in workers):
        raise ValueError("missing worker observation state")
    sizes = {w["tensor_parallel_size"] for w in workers}
    if len(sizes) != 1:
        raise ValueError("request workers disagree on configured TP size")
    size = sizes.pop()
    if size < 1 or len(workers) != size or {w["rank"] for w in workers} != set(range(size)):
        raise ValueError("request worker ranks do not cover configured TP size")
    return size


async def request_started(engine, request, request_id, lora_request=None, *, consistency=None, sampling_evidence=None):
    if consistency is not None:
        require_request_consistency_observation()
    if not enabled():
        return None
    try:
        if request.stream or request.features:
            raise ValueError("observation supports nonstreaming text generation only")
        if lora_request is not None or getattr(request, "kv_transfer_params", None) is not None:
            raise ValueError("observation does not support LoRA or KV transfer requests")
        workers = await engine.collective_rpc("rl_observation_state")
        tp_size = validate_workers(workers)
        context = {
            "request_id": request_id,
            "tensor_parallel_size": tp_size,
            "workers": sorted(workers, key=lambda w: w["rank"]),
            "prompt_token_ids": list(request.token_ids),
            "cache_salt": request.cache_salt,
        }
        if sampling_evidence is not None:
            context["sampling_evidence"] = sampling_evidence
        if consistency is not None:
            if consistency["weight_update_consistency"] != "request_drain" or any(
                w["generation"] != consistency["consistency_generation"] for w in workers
            ):
                raise ValueError("Request consistency lease differs from physical worker generations")
            context.update(consistency)
        context["receipt"] = emit("request_started", **context)
        return context
    except Exception as error:
        audit(lambda error=error: _raise(error))
        return None


def _raise(error):
    raise error


async def request_completed(engine, context, output):
    if context is None:
        return
    try:
        workers = sorted(await engine.collective_rpc("rl_observation_state"), key=lambda w: w["rank"])
        stable = context["workers"] == workers
        samples = []
        for result in output.outputs:
            generated = list(result.token_ids)
            logprobs = [row[token].logprob for token, row in zip(generated, result.logprobs, strict=True)]
            prompt = context["prompt_token_ids"]
            samples.append(
                sample_identity(
                    prompt + generated, [False] * len(prompt) + [True] * len(generated), [0.0] * len(prompt) + logprobs
                )
            )
        emit(
            "request_completed",
            request_id=context["request_id"],
            start_receipt=context["receipt"],
            workers=workers,
            stable_worker_generations=stable,
            samples=samples,
            **{
                key: context[key]
                for key in ("weight_update_consistency", "consistency_generation", "consistency_engine_id")
                if key in context
            },
        )
    except Exception as error:
        audit(lambda error=error: _raise(error))


def read_journals(directory, *, process_owners=None, allow_incomplete=False):
    rows = []
    seen = set()
    for path in sorted(Path(directory).glob("*.jsonl")):
        if process_owners is not None:
            identity = path.name.removesuffix(".jsonl").rsplit("-", 2)
            if len(identity) != 3 or (identity[0], identity[1]) not in {
                (host, str(pid)) for host, pid in process_owners
            }:
                continue
        previous, sequence, clock = None, 0, -1
        for line in path.read_text().splitlines(keepends=True):
            if allow_incomplete and not line.endswith("\n"):
                break
            try:
                row = json.loads(line)
                expected = digest({k: v for k, v in row.items() if k != "receipt"})
                if (
                    row["receipt"] in seen
                    or row["receipt"] != expected
                    or row["previous"] != previous
                    or row["sequence"] != sequence
                    or row["monotonic_ns"] < clock
                ):
                    raise ValueError(f"invalid observation journal: {path.name}")
                if process_owners is not None and (row["host"], row["pid"]) not in process_owners:
                    raise ValueError("Journal row differs from its owned filename")
            except (ValueError, KeyError, TypeError):
                if allow_incomplete:
                    break
                raise
            seen.add(row["receipt"])
            previous, clock = row["receipt"], row["monotonic_ns"]
            sequence += 1
            rows.append(row)
    if not rows and allow_incomplete:
        return []
    if not rows:
        raise ValueError("no observation journals")
    if len({r["observation_id"] for r in rows}) != 1:
        raise ValueError("observation journals contain multiple launch identities")
    return rows


def verify_consistency_chain(rows):
    """Validate the retained API lifetime and acknowledged physical reload chain."""
    from prime_rl.utils.nccl_observation import load_start_matches, request_source_matches, weight_source

    if any(row["event"] == "request_consistency_poisoned" for row in rows):
        raise ValueError("request_drain retains a poisoned engine lifetime")
    initial = [row for row in rows if row["event"] == "request_consistency_initialized"]
    if len(initial) != 1:
        raise ValueError("request_drain requires exactly one retained initial engine binding")
    first = initial[0]
    engine_id = first["payload"]["engine_id"]
    uuid.UUID(engine_id)
    if first["payload"].get("weight_update_consistency") != "request_drain":
        raise ValueError("Initial engine binding has a different consistency mode")
    states = first["payload"]["workers"]
    size = validate_workers(states)
    if (
        any(w.get("complete") is not True or w["generation"] != 0 or w.get("owner") != engine_id for w in states)
        or len({w["checkpoint_sha256"] for w in states}) != 1
    ):
        raise ValueError("Initial physical workers disagree on generation, owner or checkpoint")
    generations = {0: (first, {w["rank"]: w for w in states})}
    reloads = sorted(
        (row for row in rows if row["event"] == "request_consistent_reload_completed"),
        key=lambda row: row["payload"]["generation"],
    )
    previous, reload_ids = first, set()
    for generation, row in enumerate(reloads, 1):
        payload = row["payload"]
        request = payload["request"]
        workers = payload["workers"]
        if (
            payload.get("engine_id") != engine_id
            or payload.get("weight_update_consistency") != "request_drain"
            or payload.get("previous_reload_receipt") != previous["receipt"]
            or payload.get("cache_reset") is not True
            or payload["generation"] != generation
            or request["expected_generation"] != generation - 1
            or request["reload_id"] in reload_ids
            or (row["host"], row["pid"]) != (first["host"], first["pid"])
            or row["sequence"] <= previous["sequence"]
            or validate_workers(workers) != size
        ):
            raise ValueError("Incomplete or inconsistent request_drain reload/cache chain")
        for worker in workers:
            if (
                worker.get("complete") is not True
                or worker["generation"] != generation
                or worker.get("owner") != engine_id
                or worker["reload_id"] != request["reload_id"]
                or not request_source_matches(worker, request)
            ):
                raise ValueError("Physical worker does not bind its completed reload")
        generations[generation] = row, {w["rank"]: w for w in workers}
        reload_ids.add(request["reload_id"])
        previous = row
    by_receipt = {row["receipt"]: row for row in rows}
    observed_generations = {}
    for generation, (phase, workers) in generations.items():
        observed = phase["payload"].get("observed_workers", [])
        if validate_workers(observed) != size:
            raise ValueError("Physical engine binding lacks complete observed worker identities")
        observed_generations[generation] = {w["rank"]: w for w in observed}
        for rank, physical in workers.items():
            event = "worker_initial_state" if generation == 0 else "worker_load_completed"
            state = observed_generations[generation][rank]
            match = by_receipt.get(state.get("receipt"))
            if (
                match is None
                or match["event"] != event
                or state["generation"] != generation
                or weight_source(state, observed=True) != weight_source(physical)
                or any(match["payload"].get(key) != value for key, value in state.items() if key != "receipt")
            ):
                raise ValueError("Physical reload chain lacks matching observed worker load evidence")
    if any(row["event"] == "worker_load_failed" for row in rows):
        raise ValueError("request_drain retains a failed physical load")
    expected_initial = {w["receipt"] for w in observed_generations[0].values()}
    expected_loads = {
        w["receipt"] for generation, workers in observed_generations.items() if generation > 0 for w in workers.values()
    }
    if {row["receipt"] for row in rows if row["event"] == "worker_initial_state"} != expected_initial or {
        row["receipt"] for row in rows if row["event"] == "worker_load_completed"
    } != expected_loads:
        raise ValueError("request_drain retains orphan or unacknowledged physical worker states")
    starts_by_nonce = {}
    for row in rows:
        if row["event"] == "worker_load_started":
            key = row["payload"]["rank"], row["payload"]["nonce"]
            if key in starts_by_nonce:
                raise ValueError("Duplicate physical load start nonce")
            starts_by_nonce[key] = row
    completed_nonces = set()
    for receipt in expected_loads:
        payload = by_receipt[receipt]["payload"]
        key = payload["rank"], payload["nonce"]
        start = starts_by_nonce.get(key)
        if (
            key in completed_nonces
            or start is None
            or start["payload"]["previous"] != observed_generations[payload["generation"] - 1][payload["rank"]]
            or not load_start_matches(start["payload"], payload)
        ):
            raise ValueError("Physical load completion does not join its predecessor and start nonce")
        completed_nonces.add(key)
    if completed_nonces != starts_by_nonce.keys():
        raise ValueError("request_drain retains an incomplete physical load")
    starts = {row["receipt"]: row for row in rows if row["event"] == "request_started"}
    completions = [row for row in rows if row["event"] == "request_completed"]
    if len(completions) != len(starts) or {row["payload"]["start_receipt"] for row in completions} != starts.keys():
        raise ValueError("request_drain has missing or duplicate completed request observations")
    for row in completions:
        payload = row["payload"]
        start = starts[payload["start_receipt"]]
        generation = payload.get("consistency_generation")
        if (
            payload.get("stable_worker_generations") is not True
            or start["payload"]["workers"] != payload["workers"]
            or type(generation) is not int
            or generation not in generations
        ):
            raise ValueError("request_drain request crossed or lacks a physical generation")
        phase, physical = generations[generation]
        for candidate in (start, row):
            if (
                (candidate["host"], candidate["pid"]) != (first["host"], first["pid"])
                or candidate["sequence"] <= phase["sequence"]
                or candidate["payload"].get("consistency_engine_id") != engine_id
                or candidate["payload"].get("weight_update_consistency") != "request_drain"
                or candidate["payload"].get("consistency_generation") != generation
            ):
                raise ValueError("Request does not follow its acknowledged engine generation")
        if generation + 1 in generations and row["sequence"] >= generations[generation + 1][0]["sequence"]:
            raise ValueError("Request completion crosses an acknowledged reload")
        for worker in payload["workers"]:
            expected = physical.get(worker["rank"])
            if (
                expected is None
                or worker["generation"] != generation
                or weight_source(worker, observed=True) != weight_source(expected)
                or worker != observed_generations[generation][worker["rank"]]
            ):
                raise ValueError("Request snapshot differs from its acknowledged physical generation")
    return {
        "engine_id": engine_id,
        "initial_receipt": first["receipt"],
        "reload_receipts": [row["receipt"] for row in reloads],
        "generations": sorted(generations),
        "completed_requests": len(completions),
        "scope": "retained closed request interval; unknown journal tails and whole-run completion are not established",
    }


def verify_terminal_consistency(rows, consistency=None):
    """Require a durable native API terminal receipt; optimizer completion is separate."""
    if any(row["event"] == "request_consistency_poisoned" for row in rows):
        raise ValueError("request_drain retains a poisoned engine lifetime")
    consistency = verify_consistency_chain(rows) if consistency is None else consistency
    closed = [row for row in rows if row["event"] == "request_consistency_closed"]
    if len(closed) != 1:
        raise ValueError("request_drain requires exactly one terminal closure receipt")
    row = closed[0]
    payload = row["payload"]
    uuid.UUID(payload["close_id"])
    initial = next(r for r in rows if r["receipt"] == consistency["initial_receipt"])
    previous = consistency["reload_receipts"][-1] if consistency["reload_receipts"] else initial["receipt"]
    generation = consistency["generations"][-1]
    if (
        payload.get("weight_update_consistency") != "request_drain"
        or payload.get("engine_id") != consistency["engine_id"]
        or type(payload.get("generation")) is not int
        or payload["generation"] != generation
        or payload.get("previous_reload_receipt") != previous
        or (row["host"], row["pid"]) != (initial["host"], initial["pid"])
    ):
        raise ValueError("Terminal closure does not bind the acknowledged engine generation")
    for candidate in rows:
        if candidate["event"] in {
            "request_consistency_initialized",
            "request_consistent_reload_completed",
            "request_started",
            "request_completed",
        }:
            if (candidate["host"], candidate["pid"]) != (row["host"], row["pid"]) or candidate["sequence"] >= row[
                "sequence"
            ]:
                raise ValueError("Sampler evidence is outside the terminal API closure interval")
    acknowledgements = [r for r in rows if r["event"] == "request_consistency_close_acknowledged"]
    expected_ack = {
        "engine_id": payload["engine_id"],
        "close_id": payload["close_id"],
        "generation": generation,
        "closure_receipt": row["receipt"],
    }
    if (
        len(acknowledgements) != 1
        or acknowledgements[0]["payload"] != expected_ack
        or (acknowledgements[0]["host"], acknowledgements[0]["pid"]) == (row["host"], row["pid"])
    ):
        raise ValueError("Terminal API closure lacks its exact native orchestrator acknowledgement")
    return {
        **consistency,
        "terminal_closure_receipt": row["receipt"],
        "close_id": payload["close_id"],
        "terminal_acknowledgement_receipt": acknowledgements[0]["receipt"],
        "scope": "API request/reload journal closed through the bound terminal receipt; worker evidence checked by receipt joins; optimizer completion remains separate",
    }


def consistency_partitions(rows):
    """Partition replicas by retained frontend and physical-worker receipt ownership."""
    initial = [row for row in rows if row["event"] == "request_consistency_initialized"]
    by_receipt = {row["receipt"]: row for row in rows}
    partitions, frontends, workers = {}, {}, {}
    for row in initial:
        engine = row["payload"]["engine_id"]
        frontend = row["host"], row["pid"]
        if engine in partitions or frontend in frontends:
            raise ValueError("Duplicate policy engine or frontend ownership")
        partitions[engine] = []
        frontends[frontend] = engine
        for state in row["payload"]["observed_workers"]:
            physical = by_receipt.get(state["receipt"])
            if physical is None or physical["host"] != row["host"]:
                raise ValueError("Policy worker lacks a retained local load receipt")
            identity = physical["host"], physical["pid"]
            if identity in workers:
                raise ValueError("Policy replicas share a physical worker")
            workers[identity] = engine
    if any(identity in frontends and frontends[identity] != engine for identity, engine in workers.items()):
        raise ValueError("Policy replicas share frontend and worker processes")
    for row in rows:
        event, payload = row["event"], row["payload"]
        identity = row["host"], row["pid"]
        engine = None
        if event == "request_consistency_close_acknowledged":
            engine = payload.get("engine_id")
        elif event.startswith(("request_", "native_bf16_request_")):
            engine = frontends.get(identity)
        elif event.startswith(("worker_", "native_bf16_sampler_")):
            engine = workers.get(identity)
        else:
            continue
        if engine not in partitions:
            raise ValueError("Orphan policy event outside the retained engine roster")
        partitions[engine].append(row)
    return partitions


def verify_replica_checkpoints(partitions, rows, *, observation_id):
    """All static replicas must acknowledge the same parent and reload sequence."""
    from prime_rl.utils.nccl_observation import verify_transfers

    transfers = verify_transfers(rows, observation_id=observation_id)
    schedules = []
    broadcasts = {
        (r["payload"]["checkpoint"]["directory"], r["payload"]["checkpoint"]["content_sha256"], r["payload"]["step"])
        for r in rows
        if r["event"] == "trainer_broadcast"
    }
    for group in partitions.values():
        initial = next(r for r in group if r["event"] == "request_consistency_initialized")
        parent = [(w["rank"], w["weight_dir"], w["checkpoint_sha256"]) for w in initial["payload"]["workers"]]
        reloads = sorted(
            (r["payload"] for r in group if r["event"] == "request_consistent_reload_completed"),
            key=lambda item: item["generation"],
        )
        schedule = []
        for payload in reloads:
            request = payload["request"]
            if request.get("transport") == "nccl":
                source = transfers.get(request["transfer_id"])
                if source is None or source["payload"]["transfer"]["descriptor_sha256"] != request["descriptor_sha256"]:
                    raise ValueError("Replica reload does not bind an observed trainer transfer")
                schedule.append(
                    (
                        payload["generation"],
                        "nccl",
                        request["transfer_id"],
                        request["descriptor_sha256"],
                        request["step"],
                    )
                )
                continue
            source = (str(Path(request["weight_dir"]).resolve()), request["checkpoint_sha256"], request["step"])
            if source not in broadcasts:
                raise ValueError("Replica reload does not bind an observed trainer broadcast")
            schedule.append((payload["generation"], *source))
        terminal = [r["payload"]["generation"] for r in group if r["event"] == "request_consistency_closed"]
        schedules.append((parent, schedule, terminal))
    if not schedules or any(schedule != schedules[0] for schedule in schedules[1:]):
        raise ValueError("Policy replicas disagree on parent, checkpoint sequence or terminal generation")


def consistency_engines(summary):
    if "engines" in summary:
        return [entry["engine_id"] for entry in summary["engines"]]
    return [summary["engine_id"]]


def terminal_consistency_complete(summary):
    return (
        bool(summary)
        and all(
            entry.get("terminal_closure_receipt") and entry.get("terminal_acknowledgement_receipt")
            for entry in summary.get("engines", [summary])
        )
        and bool(summary.get("engines", [summary]))
    )


def verify(directory, observation_id=None):
    """Join an observed single-run prefix; this does not establish run completion."""
    from collections import Counter, defaultdict

    from prime_rl.utils.nccl_observation import optimizer_transfer, verify_transfers, weight_source

    rows = read_journals(directory)
    expected_id = observation_id or os.environ.get(ID_ENV)
    if not expected_id or rows[0]["observation_id"] != str(uuid.UUID(expected_id)):
        raise ValueError("observation launch identity is missing or does not match the requested run")
    by_receipt = {r["receipt"]: r for r in rows}
    requests, sent, received, consumed = defaultdict(list), {}, {}, defaultdict(Counter)
    preparations = defaultdict(dict)
    run_ids, request_ids, completed_starts, exported_sequences = set(), set(), set(), set()
    broadcasts = {}
    transfers = verify_transfers(rows, observation_id=expected_id)
    modes = {
        row["payload"].get("weight_update_consistency", "async") for row in rows if row["event"] == "request_started"
    }
    if len(modes) > 1 or not modes <= {"async", "request_drain"}:
        raise ValueError("Observation journals mix request consistency modes")
    strict_events = any(
        row["event"] in {"request_consistency_initialized", "request_consistent_reload_completed"} for row in rows
    )
    if transfers and not strict_events:
        raise ValueError("Native NCCL transfer evidence requires its owned request-drain chain")
    consistency_summary = None
    if strict_events and modes - {"request_drain"}:
        raise ValueError("Observation journals mix request consistency modes")
    if modes == {"request_drain"} or strict_events:
        engines = {row["payload"].get("consistency_engine_id") for row in rows if row["event"] == "request_started"}
        if not all(isinstance(value, str) and value for value in engines):
            raise ValueError("Observation journals mix request consistency engine lifetimes")
        initial = [row for row in rows if row["event"] == "request_consistency_initialized"]
        if len(initial) <= 1 and len(engines) > 1:
            raise ValueError("Observation journals mix request consistency engine lifetimes without replica bindings")
        if len(initial) <= 1:
            consistency_summary = verify_terminal_consistency(rows)
        else:
            partitions = consistency_partitions(rows)
            if not engines <= partitions.keys():
                raise ValueError("Request refers to an unbound policy engine")
            consistency_summary = {"engines": [verify_terminal_consistency(group) for group in partitions.values()]}
            verify_replica_checkpoints(partitions, rows, observation_id=expected_id)
    for row in rows:
        event, payload = row["event"], row["payload"]
        if event == "request_started":
            if payload["request_id"] in request_ids:
                raise ValueError("duplicate observed request identity")
            request_ids.add(payload["request_id"])
        elif event == "trainer_broadcast":
            key = (payload["checkpoint"]["directory"], payload["checkpoint"]["content_sha256"])
            if key in broadcasts:
                raise ValueError("duplicate observed trainer broadcast")
            expected_path = Path(payload["run_directory"]) / "broadcasts" / f"step_{payload['step']}"
            if Path(key[0]) != expected_path:
                raise ValueError("trainer broadcast path differs from its run and step")
            broadcasts[key] = row
    for row in rows:
        event, payload = row["event"], row["payload"]
        if event == "request_completed":
            if payload["start_receipt"] in completed_starts:
                raise ValueError("duplicate request completion")
            completed_starts.add(payload["start_receipt"])
            start = by_receipt.get(payload["start_receipt"])
            if (
                start is None
                or start["event"] != "request_started"
                or start["payload"]["request_id"] != payload["request_id"]
            ):
                raise ValueError("request completion has no matching start")
            if not payload["stable_worker_generations"] or start["payload"]["workers"] != payload["workers"]:
                continue
            for field in ("weight_update_consistency", "consistency_generation", "consistency_engine_id"):
                if start["payload"].get(field) != payload.get(field):
                    raise ValueError("Request consistency metadata changed inside its lease")
            if payload.get("weight_update_consistency") == "request_drain":
                if any(w["generation"] != payload["consistency_generation"] for w in payload["workers"]):
                    raise ValueError("Request lease generation differs from physical worker state")
            workers = payload["workers"]
            if validate_workers(workers) != start["payload"]["tensor_parallel_size"]:
                raise ValueError("request TP size differs from its worker states")
            if len({(digest(weight_source(w, observed=True)), w["generation"]) for w in workers}) != 1:
                raise ValueError("request workers have mixed checkpoint identities or load generations")
            for worker in payload["workers"]:
                load = by_receipt.get(worker["receipt"])
                if load is None or load["event"] not in {"worker_initial_state", "worker_load_completed"}:
                    raise ValueError("request worker has no completed load receipt")
                if any(load["payload"][key] != value for key, value in worker.items() if key != "receipt"):
                    raise ValueError("worker state differs from its load receipt")
            for sample in payload["samples"]:
                requests[sample["sample_sha256"]].append(payload)
        elif event in {"batch_sent", "batch_received"}:
            target = sent if event == "batch_sent" else received
            key = (payload["path"], payload["step"])
            if key in target:
                raise ValueError("duplicate observed batch")
            target[key] = payload
        elif event == "trainer_tokens":
            if not payload["sample"]["supported"]:
                raise ValueError("unsupported trainer sample: " + payload["sample"]["unsupported_reason"])
            identity = (payload["run_id"], payload["export_step"], payload["rank"], payload["export_sequence_idx"])
            if identity in exported_sequences:
                raise ValueError("duplicate trainer token export")
            exported_sequences.add(identity)
            run_ids.add(payload["run_id"])
            consumed[payload["export_step"]][payload["sample"]["sample_sha256"]] += 1
        elif event == "training_sample_prepared":
            source, prepared, limit = payload["source"], payload["prepared"], payload["seq_len"]
            if type(limit) is not int or limit < 1 or prepared["tokens"] != min(source["tokens"], limit):
                raise ValueError("invalid observed trainer truncation boundary")
            if prepared["supervised_tokens"] > source["supervised_tokens"]:
                raise ValueError("trainer preparation added supervised tokens")
            preparations[source["sample_sha256"]][digest(payload)] = payload
    if not sent or sent.keys() != received.keys():
        raise ValueError("sent and received batch sets differ")
    if len({p["run_directory"] for p in sent.values()}) != 1 or len(run_ids) > 1:
        raise ValueError("observation verification requires exactly one training run")
    run_directory = next(iter(sent.values()))["run_directory"]
    if any(
        row["payload"]["run_directory"] != run_directory or row["payload"]["run_id"] not in run_ids
        for row in [*broadcasts.values(), *transfers.values()]
    ):
        raise ValueError("trainer broadcasts do not belong to the observed training run")
    expected, used = defaultdict(Counter), Counter()
    joined = []
    for key, payload in sorted(sent.items()):
        if payload != received[key]:
            raise ValueError("serialized sent and received batches differ")
        for sample in payload["samples"]:
            if not sample["supported"]:
                raise ValueError("unsupported shipped sample: " + sample["unsupported_reason"])
            identity = sample["sample_sha256"]
            candidates = []
            spans = sample.get("sampling_spans", [{"sample_sha256": identity}])
            for span in spans:
                span_identity = span["sample_sha256"]
                matches = requests[span_identity]
                if not matches or used[span_identity] >= len(matches):
                    raise ValueError("shipped sample lacks completed sampler evidence")
                versions = {digest(c["workers"]) for c in matches}
                if consistency_summary is not None and "engines" in consistency_summary:
                    versions = {
                        digest(
                            [
                                {
                                    "rank": w["rank"],
                                    "generation": w["generation"],
                                    "weight_source": weight_source(w, observed=True),
                                }
                                for w in c["workers"]
                            ]
                        )
                        for c in matches
                    }
                if len(versions) != 1:
                    raise ValueError("ambiguous physical weight generation for shipped sample")
                candidates.extend(matches)
                used[span_identity] += 1
            if not candidates:
                raise ValueError("shipped sample lacks completed sampler evidence")
            prepared = sample
            if identity in preparations:
                if len(preparations[identity]) != 1:
                    raise ValueError("ambiguous observed trainer preparation for shipped sample")
                preparation = next(iter(preparations[identity].values()))
                if preparation["source"] != sample:
                    raise ValueError("trainer preparation source differs from shipped sample")
                prepared = preparation["prepared"]
            workers = list({w["receipt"]: w for c in candidates for w in c["workers"]}.values())
            changed = all(
                w["generation"] > 0 and by_receipt[w["receipt"]]["payload"].get("sampled_change") == "observed"
                for w in workers
            )
            identities = [weight_source(w, observed=True) for w in workers]
            sources = [
                transfers.get(source["transfer_id"])
                if source["transport"] == "nccl"
                else broadcasts.get((source["directory"], source["content_sha256"]))
                for source in identities
            ]
            trainer_reload = changed and all(optimizer_transfer(source) for source in sources)
            joined.append(
                {
                    "step": payload["step"],
                    "sample_sha256": identity,
                    "trainer_sample_sha256": prepared["sample_sha256"],
                    "sampling_spans": sample.get("sampling_spans"),
                    "shipped_tokens": sample["tokens"],
                    "trainer_tokens": prepared["tokens"],
                    "trainer_supervised_tokens": prepared["supervised_tokens"],
                    "request_ids": sorted({c["request_id"] for c in candidates}),
                    "worker_load_receipts": [w["receipt"] for w in workers],
                    "sampled_parameter_change_observed": changed,
                    "trainer_broadcast_receipts": sorted(
                        {
                            source["receipt"]
                            for source in sources
                            if source is not None and source["event"] == "trainer_broadcast"
                        }
                    ),
                    "trainer_broadcast_steps": sorted(
                        {
                            source["payload"]["step"]
                            for source in sources
                            if source is not None and source["event"] == "trainer_broadcast"
                        }
                    ),
                    "observed_trainer_reload": trainer_reload and prepared["supported"],
                }
            )
            if any(source["transport"] == "nccl" for source in identities):
                joined[-1]["trainer_transfer_receipts"] = sorted(
                    {
                        source["receipt"]
                        for source in sources
                        if source is not None and source["event"] == "trainer_transfer"
                    }
                )
                joined[-1]["trainer_transfer_steps"] = sorted(
                    {
                        source["payload"]["step"]
                        for source in sources
                        if source is not None and source["event"] == "trainer_transfer"
                    }
                )
            if prepared["supported"]:
                expected[payload["step"]][prepared["sample_sha256"]] += 1
    if dict(expected) != dict(consumed):
        raise ValueError("trainer tokens do not exactly cover shipped samples")
    updated = sum(row["observed_trainer_reload"] for row in joined)
    return {
        "schema_version": 1,
        "status": "observed_sampler_to_trainer_token_flow" if updated else "inconclusive_no_observed_trainer_reload",
        "weight_update_consistency": "request_drain" if consistency_summary is not None else "async",
        "request_consistency": consistency_summary,
        "samples_from_observed_trainer_reload": updated,
        "completed_run": False,
        "optimizer_steps_verified": False,
        "joined_samples": joined,
        "limits": [
            "Sampled parameter changes are not full tensor equality.",
            "Generation state brackets each request; it is not a numerical parity result.",
            "Request cache salts are retained; KV-cache correctness is not established by worker load generations.",
            "Sampled spans match complete sampler responses with exact prompt prefixes; trainer truncation requires explicit preparation evidence.",
            "Adjacent responses need separating context tokens; exports with trailing context need a nonempty environment name.",
            "Journals provide consistency checks, not producer authentication.",
            "Token export follows backward, not the optimizer step; native completion needs separate evidence.",
            "Only the retained prefix is checked; missing journal tails are not detectable.",
        ],
    }


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Verify ordinary RL observation journals")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--observation-id", help=f"Launch UUID; defaults to {ID_ENV}")
    args = parser.parse_args()
    result = verify(args.directory, args.observation_id)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["status"] == "observed_sampler_to_trainer_token_flow" else 2)
