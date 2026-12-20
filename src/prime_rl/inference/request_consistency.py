"""Native serving adapters for the opt-in complete-request reload contract."""

import json
import os
from dataclasses import asdict
from pathlib import Path

from prime_rl.utils.request_consistency import ReloadRequest
from prime_rl.utils.rl_observation import (
    audit,
    checkpoint_manifest,
    digest,
    emit,
    require_request_consistency_observation,
    unchanged_manifest,
    validate_workers,
)


def checkpoint_schema(path):
    from safetensors import safe_open

    schema = {}
    locations = {}
    for shard in sorted(Path(path).glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                if name in schema:
                    raise ValueError(f"Duplicate checkpoint tensor: {name}")
                schema[name] = tensors.get_slice(name).get_shape()
                locations[name] = shard.name
    if not schema:
        raise ValueError("Request-consistent checkpoint has no tensors")
    index = Path(path) / "model.safetensors.index.json"
    if index.exists() and json.loads(index.read_text()).get("weight_map") != locations:
        raise ValueError("Checkpoint index does not match its tensor-to-shard mapping")
    return schema


def validate_worker_support(worker):
    config = worker.vllm_config
    parallel = config.parallel_config
    model = config.model_config
    hf = model.hf_config
    dense_types = {"qwen3", "qwen2", "llama", "mistral", "gemma", "gemma2"}
    if (
        parallel.data_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or config.lora_config
        or config.speculative_config
        or config.kv_transfer_config
        or model.quantization
        or getattr(hf, "quantization_config", None)
        or hf.model_type not in dense_types
        or any(getattr(hf, field, 0) for field in ("num_experts", "num_local_experts", "n_routed_experts"))
    ):
        raise ValueError(
            "request_drain requires an unquantized dense text model, DP1/PP1, without LoRA/speculation/KV transfer"
        )


def worker_consistency_state(worker):
    validate_worker_support(worker)
    state = getattr(worker, "_request_consistency_state", None)
    if state is None:
        worker.request_consistency_synchronize()
        source = checkpoint_manifest(worker.model_runner.model_config.model)
        worker._request_consistency_schema = checkpoint_schema(source["directory"])
        unchanged_manifest(source)
        state = {
            "rank": worker.rank,
            "tensor_parallel_size": worker.vllm_config.parallel_config.tensor_parallel_size,
            "generation": 0,
            "checkpoint_sha256": source["content_sha256"],
            "weight_dir": source["directory"],
            "reload_id": None,
            "owner": None,
            "complete": True,
        }
        worker._request_consistency_state = state
    if state["complete"] is not True:
        raise RuntimeError("Incomplete request-consistent load; restart the full engine")
    return dict(state)


def bind_worker(worker, owner):
    before = worker_consistency_state(worker)
    if before["owner"] is not None or before["generation"] != 0:
        raise RuntimeError("Worker already belongs to an API lifetime; restart the full engine")
    if not isinstance(owner, str) or not owner:
        raise ValueError("Missing API lifetime identity")
    worker._request_consistency_state = {**before, "owner": owner}
    return dict(worker._request_consistency_state)


def reload_worker(worker, payload, owner):
    request = ReloadRequest(**payload)
    before = worker_consistency_state(worker)
    if before["owner"] != owner or owner is None:
        raise ValueError("Worker belongs to a different API lifetime")
    if before["generation"] != request.expected_generation:
        raise ValueError("Worker generation differs from the requested predecessor")
    manifest = checkpoint_manifest(request.weight_dir)
    if manifest["content_sha256"] != request.checkpoint_sha256:
        raise ValueError("Worker checkpoint bytes differ from the reload identity")
    if checkpoint_schema(request.weight_dir) != worker._request_consistency_schema:
        raise ValueError("Reload tensor keys/shapes differ from the complete initial checkpoint")
    unchanged_manifest(manifest)
    worker._request_consistency_state = {**before, "complete": False}
    worker.update_weights_from_path(request.weight_dir)
    worker.request_consistency_synchronize()
    unchanged_manifest(manifest)
    state = {
        **before,
        "generation": request.expected_generation + 1,
        "checkpoint_sha256": request.checkpoint_sha256,
        "weight_dir": manifest["directory"],
        "reload_id": request.reload_id,
        "complete": True,
    }
    worker._request_consistency_state = state
    return dict(state)


def validate_worker_states(states, *, generation, request=None, owner=None):
    if not isinstance(states, list) or not states:
        raise ValueError("Missing physical worker completion states")
    sizes = {row["tensor_parallel_size"] for row in states}
    if len(sizes) != 1 or sizes != {len(states)} or {row["rank"] for row in states} != set(range(len(states))):
        raise ValueError("Physical completion states do not cover all tensor-parallel ranks")
    if any(row["complete"] is not True or row["generation"] != generation for row in states):
        raise ValueError("Workers disagree on the completed physical generation")
    if len({row["checkpoint_sha256"] for row in states}) != 1:
        raise ValueError("Workers disagree on the loaded checkpoint")
    if owner is not None and any(row["owner"] != owner for row in states):
        raise ValueError("Workers belong to a different API lifetime")
    if request is not None:
        if any(
            row["checkpoint_sha256"] != request.checkpoint_sha256
            or row["weight_dir"] != str(Path(request.weight_dir).resolve())
            or row["reload_id"] != request.reload_id
            for row in states
        ):
            raise ValueError("Physical completion states do not bind this reload")
    return generation


class VllmReloadPort:
    def __init__(self, engine, owner, native_bf16=None):
        self.engine = engine
        self.owner = owner
        self.native_bf16 = native_bf16
        self.exact_readback_dir = os.environ.get("PRIME_RL_EXACT_WEIGHT_READBACK_DIR")
        if native_bf16 is not None and self.exact_readback_dir:
            raise ValueError("native_bf16 does not support FP32 exact-weight readback")
        self.exact_reload_artifact = os.environ.get("PRIME_RL_EXACT_RELOAD_ARTIFACT_KIND", "filesystem_broadcast")
        if self.exact_readback_dir and self.exact_reload_artifact not in {"filesystem_broadcast", "hf_export"}:
            raise ValueError("Exact readback requires an explicit supported artifact kind")

    async def initialize(self):
        require_request_consistency_observation()
        states = await self.engine.collective_rpc("request_consistency_bind", args=(self.owner,))
        validate_worker_states(states, generation=0, owner=self.owner)
        self._require_empty_frontend()
        exact = None
        native = None
        if self.native_bf16 is not None:
            await self.fence()
            native = await self.engine.collective_rpc("native_bf16_initialize", args=(self.owner,))
            self._validate_native(native, generation=0)
            if await self.engine.reset_prefix_cache(reset_running_requests=False, reset_connector=True) is not True:
                raise ValueError("Native BF16 initial cache invalidation was not acknowledged")
            await self.engine.resume_generation()
        if self.exact_readback_dir:
            await self.fence()
            exact = await self._exact_readback(states, "released_parent_upcast", "hf_export")
            await self.engine.resume_generation()
        observed = await self._observed_workers(states)
        if native is not None:
            self._validate_native(native, generation=0, observed=observed)
        self.previous_reload_receipt = audit(
            lambda: emit(
                "request_consistency_initialized",
                _durable=exact is not None or native is not None,
                weight_update_consistency="request_drain",
                engine_id=self.owner,
                workers=states,
                observed_workers=observed,
                exact_weight_readback=exact,
                native_bf16=native,
                native_bf16_initial_cache_reset=True if native is not None else None,
            )
        )

    async def _exact_readback(self, states, scope, artifact_kind):
        if len(states) != 1:
            raise ValueError("Exact weight readback requires TP1")
        self._require_empty_frontend()
        state = states[0]
        output = str(Path(self.exact_readback_dir) / self.owner / f"generation-{state['generation']}")
        reports = await self.engine.collective_rpc(
            "request_consistency_exact_readback", args=(state, scope, output, artifact_kind)
        )
        if (
            len(reports) != 1
            or reports[0]["status"] != "passed"
            or reports[0]["before"] != state
            or reports[0]["after"] != state
            or reports[0]["scope"] != scope
            or reports[0]["artifact_kind"] != artifact_kind
        ):
            raise ValueError("Exact weight readback does not bind the completed load")
        self._require_empty_frontend()
        return {
            "report": str(Path(output) / "report.json"),
            "report_content_sha256": digest(reports[0]),
            "scope": scope,
            "artifact_kind": artifact_kind,
            "generation": state["generation"],
            "checkpoint_sha256": state["checkpoint_sha256"],
        }

    async def _observed_workers(self, physical):
        observed = await self.engine.collective_rpc("rl_observation_state")
        if validate_workers(observed) != len(physical):
            raise ValueError("Observed worker set differs from the physical engine")
        by_rank = {worker["rank"]: worker for worker in physical}
        for worker in observed:
            bound = by_rank[worker["rank"]]
            if (
                worker["generation"] != bound["generation"]
                or worker["checkpoint"]["content_sha256"] != bound["checkpoint_sha256"]
                or worker["checkpoint"]["directory"] != bound["weight_dir"]
                or not worker.get("receipt")
            ):
                raise ValueError("Observed worker does not bind the completed physical state")
        return observed

    def _validate_native(self, states, *, generation, observed=None):
        if not isinstance(states, list) or len(states) != 1:
            raise ValueError("Native BF16 requires one complete sampler owner")
        process = states[0]["process"]
        load = process["load"]
        if (
            process["recipe"] != self.native_bf16
            or process["recipe_sha256"] != digest(self.native_bf16)
            or process["role"] != "sampler"
            or process["rank"] != 0
            or load["owner"] != self.owner
            or load["generation"] != generation
            or load["rank"] != 0
            or process["pid"] != load["pid"]
            or load["complete"] is not True
        ):
            raise ValueError("Native BF16 receipt differs from its API owner, recipe or generation")
        if observed is not None:
            from prime_rl.utils.native_bf16 import validate_sampler_bindings

            validate_sampler_bindings(
                states, observed, recipe=self.native_bf16, owner=self.owner, generation=generation
            )

    async def record_native_bf16_close(self, close_id, generation):
        self._require_empty_frontend()
        closed = await self.engine.collective_rpc("native_bf16_close", args=(self.owner, generation))
        self._validate_native([row["state"] for row in closed], generation=generation)
        if any(
            row["owner"] != self.owner
            or row["generation"] != generation
            or row["rank"] != 0
            or row["pid"] != row["state"]["process"]["pid"]
            or not row["receipt"]
            for row in closed
        ):
            raise ValueError("Native BF16 closure does not bind the terminal owner")
        return emit(
            "request_consistency_closed",
            _durable=True,
            weight_update_consistency="request_drain",
            engine_id=self.owner,
            close_id=close_id,
            generation=generation,
            previous_reload_receipt=self.previous_reload_receipt,
            native_bf16=closed,
        )

    def _require_empty_frontend(self):
        requests = self.engine.output_processor.request_states
        if not isinstance(requests, dict) or requests:
            raise RuntimeError("Unexpected engine requests outside request-consistency leases")

    async def fence(self):
        self._require_empty_frontend()
        await self.engine.pause_generation(mode="wait", clear_cache=False)
        self._require_empty_frontend()

    def record_close(self, close_id, generation):
        require_request_consistency_observation()
        return audit(
            lambda: emit(
                "request_consistency_closed",
                _durable=True,
                weight_update_consistency="request_drain",
                engine_id=self.owner,
                close_id=close_id,
                generation=generation,
                previous_reload_receipt=self.previous_reload_receipt,
            )
        )

    def record_poison(self, *, generation, operation, phase, request, reason):
        require_request_consistency_observation()
        return audit(
            lambda: emit(
                "request_consistency_poisoned",
                _durable=True,
                weight_update_consistency="request_drain",
                engine_id=self.owner,
                generation=generation,
                previous_reload_receipt=self.previous_reload_receipt,
                operation=operation,
                phase=phase,
                request=request,
                reason=reason,
            )
        )

    async def load(self, request):
        states = await self.engine.collective_rpc(
            "request_consistent_update_weights", args=(asdict(request), self.owner)
        )
        generation = validate_worker_states(
            states, generation=request.expected_generation + 1, request=request, owner=self.owner
        )
        observed = await self._observed_workers(states)
        exact = (
            await self._exact_readback(states, "post_update_fp32", self.exact_reload_artifact)
            if self.exact_readback_dir
            else None
        )
        self.completed_load = {
            "request": asdict(request),
            "workers": states,
            "observed_workers": observed,
            "generation": generation,
            "exact_weight_readback": exact,
        }
        if self.native_bf16 is not None:
            native = await self.engine.collective_rpc("native_bf16_state")
            self._validate_native(native, generation=generation, observed=observed)
            self.completed_load["native_bf16"] = native
        return generation

    async def reset_cache(self):
        self.cache_reset_ack = await self.engine.reset_prefix_cache(reset_running_requests=False, reset_connector=True)
        return self.cache_reset_ack

    async def resume(self):
        await self.engine.resume_generation()
        self.previous_reload_receipt = audit(
            lambda: emit(
                "request_consistent_reload_completed",
                weight_update_consistency="request_drain",
                engine_id=self.owner,
                previous_reload_receipt=self.previous_reload_receipt,
                cache_reset=self.cache_reset_ack,
                **self.completed_load,
            )
        )


def validate_token_request(request, lora_request=None):
    if (
        request.stream
        or request.features
        or lora_request is not None
        or getattr(request, "kv_transfer_params", None) is not None
    ):
        raise ValueError("request_drain supports only nonstreaming text requests without LoRA or KV transfer")


class RequestConsistencyRoutes:
    """Default-deny prevents upstream generating/admin routes bypassing the gate."""

    ALLOWED = {
        ("GET", "/health"),
        ("GET", "/liveness"),
        ("GET", "/v1/models"),
        ("GET", "/metrics"),
        ("GET", "/consistent/status"),
        ("POST", "/inference/v1/generate"),
        ("POST", "/consistent/reload"),
        ("POST", "/consistent/close"),
    }

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] == "http" and (scope["method"], scope["path"]) not in self.ALLOWED:
            body = json.dumps({"error": "Endpoint is unsupported with request_drain consistency"}).encode()
            await send(
                {"type": "http.response.start", "status": 409, "headers": [(b"content-type", b"application/json")]}
            )
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send)
