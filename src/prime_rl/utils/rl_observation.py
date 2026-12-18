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


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def emit(event, **payload):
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
        _writer[1].write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        _writer[1].flush()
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
    return {
        "tokens_mask_sha256": digest([token_ids, mask]),
        "sample_sha256": digest([token_ids, mask, [struct.pack("!f", value).hex() for value in selected]]),
        "tokens": len(token_ids),
        "supervised_tokens": sum(mask),
        "supported": any(mask),
        "unsupported_reason": None if any(mask) else "no supervised tokens",
    }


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


async def request_started(engine, request, request_id, lora_request=None):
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
        )
    except Exception as error:
        audit(lambda error=error: _raise(error))


def read_journals(directory):
    rows = []
    seen = set()
    for path in sorted(Path(directory).glob("*.jsonl")):
        previous, sequence, clock = None, 0, -1
        for line in path.read_text().splitlines():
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
            seen.add(row["receipt"])
            previous, clock = row["receipt"], row["monotonic_ns"]
            sequence += 1
            rows.append(row)
    if not rows:
        raise ValueError("no observation journals")
    if len({r["observation_id"] for r in rows}) != 1:
        raise ValueError("observation journals contain multiple launch identities")
    return rows


def verify(directory, observation_id=None):
    """Join an observed single-run prefix; this does not establish run completion."""
    from collections import Counter, defaultdict

    rows = read_journals(directory)
    expected_id = observation_id or os.environ.get(ID_ENV)
    if not expected_id or rows[0]["observation_id"] != str(uuid.UUID(expected_id)):
        raise ValueError("observation launch identity is missing or does not match the requested run")
    by_receipt = {r["receipt"]: r for r in rows}
    requests, sent, received, consumed = defaultdict(list), {}, {}, defaultdict(Counter)
    run_ids, request_ids, completed_starts, exported_sequences = set(), set(), set(), set()
    broadcasts = {}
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
            workers = payload["workers"]
            if validate_workers(workers) != start["payload"]["tensor_parallel_size"]:
                raise ValueError("request TP size differs from its worker states")
            if len({(w["checkpoint"]["content_sha256"], w["generation"]) for w in workers}) != 1:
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
    if not sent or sent.keys() != received.keys():
        raise ValueError("sent and received batch sets differ")
    if len({p["run_directory"] for p in sent.values()}) != 1 or len(run_ids) > 1:
        raise ValueError("observation verification requires exactly one training run")
    run_directory = next(iter(sent.values()))["run_directory"]
    if any(
        row["payload"]["run_directory"] != run_directory or row["payload"]["run_id"] not in run_ids
        for row in broadcasts.values()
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
            candidates = requests[identity]
            if not candidates or used[identity] >= len(candidates):
                raise ValueError("shipped sample lacks completed sampler evidence")
            versions = {digest(c["workers"]) for c in candidates}
            if len(versions) != 1:
                raise ValueError("ambiguous physical weight generation for shipped sample")
            workers = candidates[0]["workers"]
            changed = all(
                w["generation"] > 0 and by_receipt[w["receipt"]]["payload"].get("sampled_change") == "observed"
                for w in workers
            )
            sources = [
                broadcasts.get((w["checkpoint"]["directory"], w["checkpoint"]["content_sha256"])) for w in workers
            ]
            trainer_reload = changed and all(source is not None for source in sources)
            joined.append(
                {
                    "step": payload["step"],
                    "sample_sha256": identity,
                    "request_ids": sorted({c["request_id"] for c in candidates}),
                    "worker_load_receipts": [w["receipt"] for w in workers],
                    "sampled_parameter_change_observed": changed,
                    "trainer_broadcast_receipts": sorted(
                        {source["receipt"] for source in sources if source is not None}
                    ),
                    "trainer_broadcast_steps": sorted(
                        {source["payload"]["step"] for source in sources if source is not None}
                    ),
                    "observed_trainer_reload": trainer_reload,
                }
            )
            expected[payload["step"]][identity] += 1
            used[identity] += 1
    if dict(expected) != dict(consumed):
        raise ValueError("trainer tokens do not exactly cover shipped samples")
    updated = sum(row["observed_trainer_reload"] for row in joined)
    return {
        "schema_version": 1,
        "status": "observed_sampler_to_trainer_token_flow" if updated else "inconclusive_no_observed_trainer_reload",
        "samples_from_observed_trainer_reload": updated,
        "completed_run": False,
        "optimizer_steps_verified": False,
        "joined_samples": joined,
        "limits": [
            "Sampled parameter changes are not full tensor equality.",
            "Generation state brackets each request; it is not a numerical parity result.",
            "Request cache salts are retained; KV-cache correctness is not established by worker load generations.",
            "Exact whole-sequence matching does not qualify truncated or multi-turn packed samples.",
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
