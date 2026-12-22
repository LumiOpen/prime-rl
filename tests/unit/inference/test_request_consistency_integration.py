"""CPU integration of native serving code, queued engines and filesystem manifests."""

import ast
import asyncio
import json
import uuid
from contextlib import nullcontext
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
import pytest

from prime_rl.configs.inference import InferenceConfig, validate_request_drain_args
from prime_rl.configs.shared import ClientConfig
from prime_rl.inference.request_consistency import (
    RequestConsistencyRoutes,
    VllmReloadPort,
    bind_worker,
    checkpoint_schema,
    reload_worker,
    validate_token_request,
    validate_worker_states,
    worker_consistency_state,
)
from prime_rl.utils import rl_observation as obs
from prime_rl.utils.request_consistency import ConsistencyPoisoned, ReloadRequest, RequestConsistency
from prime_rl.utils.request_consistency_client import RequestConsistencyClient


@pytest.fixture(autouse=True)
def strict_journal(tmp_path, monkeypatch):
    monkeypatch.setenv(obs.ENV, str(tmp_path / "observations"))
    monkeypatch.setenv(obs.ID_ENV, str(uuid.uuid4()))
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")


def checkpoint(tmp_path, name, value):
    import torch
    from safetensors.torch import save_file

    path = tmp_path / name
    path.mkdir()
    save_file({"weight": torch.full((2, 3), float(sum(value)))}, str(path / "model.safetensors"))
    (path / "config.json").write_text('{"model_type":"qwen3"}')
    return path


def worker(path):
    import torch
    from safetensors.torch import load_file

    config = NS(
        parallel_config=NS(data_parallel_size=1, pipeline_parallel_size=1, tensor_parallel_size=1),
        model_config=NS(quantization=None, hf_config=NS(model_type="qwen3")),
        lora_config=None,
        speculative_config=None,
        kv_transfer_config=None,
    )
    model = torch.nn.Linear(3, 2, bias=False)
    model.load_state_dict(load_file(path / "model.safetensors"))
    value = NS(rank=0, vllm_config=config, model_runner=NS(model_config=NS(model=str(path)), model=model))

    def load(path):
        with obs.observe_reload(value, path, model):
            model.load_state_dict(load_file(Path(path) / "model.safetensors"))

    value.update_weights_from_path = load
    value.request_consistency_synchronize = lambda: None
    return value


async def initialize_native_app(engine, mode):
    source = Path(__file__).parents[3] / "src/prime_rl/inference/vllm/server.py"
    node = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "custom_init_app_state"
    )

    async def upstream(engine, state, args, tasks):
        state.serving_tokens = None
        state.upstream_initialized = True

    namespace = {
        "init_app_state": upstream,
        "settings": lambda: None,
        "logger": NS(info=lambda *args: None),
        "EngineClient": object,
        "State": NS,
        "Namespace": NS,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    state = NS()
    args = NS(liveness_timeout_seconds=10, request_drain_timeout_s=1)
    if mode is not None:
        args.weight_update_consistency = mode
    await namespace["custom_init_app_state"](engine, state, args, ())
    assert state.upstream_initialized and state.liveness_timeout_seconds == 10
    return state


@pytest.mark.parametrize("mode", [None, "async"])
def test_native_app_initialization_keeps_default_and_async_without_consistency_callbacks(mode):
    state = asyncio.run(initialize_native_app(object(), mode))
    assert not hasattr(state, "request_consistency") and not hasattr(state, "consistency_engine_id")


def test_native_config_defaults_and_strict_overrides():
    assert InferenceConfig().weight_update_consistency == "async"
    assert ClientConfig().weight_update_consistency is None
    config = InferenceConfig(weight_update_consistency="request_drain")
    assert config.to_vllm().weight_update_consistency == "request_drain"
    for override in (
        {"pipeline_parallel_size": 2},
        {"speculative_config": {"method": "ngram"}},
        {"api_server_count": 2},
        {"headless": True},
        {"quantization": "fp8"},
        {"kv_transfer_config": {"kv_connector": "test"}},
        {"weight_update_consistency": "async"},
    ):
        with pytest.raises(ValueError):
            validate_request_drain_args(config.to_vllm(), override)
    for kwargs in (
        {"enable_lora": True},
        {"parallel": {"dp": 2}},
        {"quantization": "mxfp8"},
        {"weight_broadcast": {"type": "nccl"}},
        {"deployment": {"type": "multi_node"}},
    ):
        with pytest.raises(ValueError):
            InferenceConfig(weight_update_consistency="request_drain", **kwargs)
    with pytest.raises(ValueError, match="same direct endpoint"):
        ClientConfig(
            weight_update_consistency="request_drain", admin_base_url=["http://different:8000"]
        ).validate_request_consistency()


def test_combined_config_derives_one_mode_and_rejects_disagreement():
    from prime_rl.configs.rl import RLConfig

    source = {"trainer": {}, "orchestrator": {}, "inference": {"weight_update_consistency": "request_drain"}}
    config = RLConfig.model_validate(source)
    assert config.orchestrator.model.client.weight_update_consistency == "request_drain"
    assert config.orchestrator.model.client.request_drain_timeout_s == config.inference.request_drain_timeout_s
    assert config.weight_broadcast.type == config.inference.weight_broadcast.type == "filesystem"
    assert config.trainer.weight_broadcast.type == config.orchestrator.weight_broadcast.type == "filesystem"
    source["orchestrator"] = {"model": {"client": {"weight_update_consistency": "async"}}}
    with pytest.raises(ValueError, match="differ"):
        RLConfig.model_validate(source)
    source["orchestrator"] = {"eval": {"env": [{"id": "reverse-text"}]}}
    with pytest.raises(ValueError, match="separate frozen"):
        RLConfig.model_validate(source)
    source["orchestrator"] = {"model": {"client": {"request_drain_timeout_s": 1}}}
    with pytest.raises(ValueError, match="request_drain_timeout_s differ"):
        RLConfig.model_validate(source)


def test_standalone_strict_orchestrator_rejects_chat_evaluation():
    from prime_rl.configs.orchestrator import OrchestratorConfig

    evaluation = {"env": [{"id": "reverse-text"}]}
    assert OrchestratorConfig(eval=evaluation).eval is not None
    with pytest.raises(ValueError, match="separate frozen endpoint"):
        OrchestratorConfig(model={"client": {"weight_update_consistency": "request_drain"}}, eval=evaluation)


def test_managed_drain_budget_preserves_unset_versus_explicit_client_timeout():
    from prime_rl.configs.rl import RLConfig

    source = {
        "trainer": {},
        "orchestrator": {"model": {"client": {"weight_update_consistency": "request_drain"}}},
        "inference": {"weight_update_consistency": "request_drain", "request_drain_timeout_s": 600},
    }
    assert RLConfig.model_validate(source).orchestrator.model.client.request_drain_timeout_s == 600
    source["orchestrator"]["model"]["client"]["request_drain_timeout_s"] = 300
    with pytest.raises(ValueError, match="request_drain_timeout_s differ"):
        RLConfig.model_validate(source)


def test_worker_binding_prevents_api_only_recovery(tmp_path):
    source = checkpoint(tmp_path, "base", b"base")
    value = worker(source)
    state = bind_worker(value, "first")
    assert state["generation"] == 0
    with pytest.raises(RuntimeError, match="restart the full engine"):
        bind_worker(value, "second")
    with pytest.raises(RuntimeError, match="restart the full engine"):
        bind_worker(value, "first")


def test_worker_reload_binds_bytes_owner_and_poison(tmp_path):
    source, target = checkpoint(tmp_path, "base", b"base"), checkpoint(tmp_path, "target", b"target")
    value = worker(source)
    bind_worker(value, "frontend")
    request = ReloadRequest("load", str(target), obs.checkpoint_manifest(target)["content_sha256"], 1, 0)
    payload = vars(request)
    with pytest.raises(ValueError, match="different API"):
        reload_worker(value, payload, "other")
    completed = reload_worker(value, payload, "frontend")
    assert validate_worker_states([completed], generation=1, request=request, owner="frontend") == 1
    request2 = ReloadRequest("failed", str(target), request.checkpoint_sha256, 2, 1)

    def fail(path):
        raise RuntimeError("partial load")

    value.update_weights_from_path = fail
    with pytest.raises(RuntimeError, match="partial load"):
        reload_worker(value, vars(request2), "frontend")
    with pytest.raises(RuntimeError, match="Incomplete"):
        worker_consistency_state(value)


def test_device_completion_failure_leaves_worker_incomplete(tmp_path):
    source, target = checkpoint(tmp_path, "base", b"base"), checkpoint(tmp_path, "target", b"target")
    value = worker(source)
    bind_worker(value, "frontend")
    request = ReloadRequest("load", str(target), obs.checkpoint_manifest(target)["content_sha256"], 1, 0)

    def fail():
        raise RuntimeError("device completion failed")

    value.request_consistency_synchronize = fail
    with pytest.raises(RuntimeError, match="device completion"):
        reload_worker(value, vars(request), "frontend")
    with pytest.raises(RuntimeError, match="Incomplete"):
        worker_consistency_state(value)


def test_incomplete_checkpoint_rejected_before_mutation(tmp_path):
    import torch
    from safetensors.torch import save_file

    source, target = checkpoint(tmp_path, "base", b"base"), checkpoint(tmp_path, "target", b"target")
    value = worker(source)
    bind_worker(value, "frontend")
    save_file({"unexpected": torch.zeros(2, 3)}, str(target / "model.safetensors"))
    request = ReloadRequest("load", str(target), obs.checkpoint_manifest(target)["content_sha256"], 1, 0)

    def no_load(path):
        pytest.fail("incomplete checkpoint reached model mutation")

    value.update_weights_from_path = no_load
    with pytest.raises(ValueError, match="keys/shapes"):
        reload_worker(value, vars(request), "frontend")
    assert worker_consistency_state(value)["generation"] == 0


def test_checkpoint_index_cannot_hide_a_present_shard(tmp_path):
    source = checkpoint(tmp_path, "indexed", b"base")
    index = source / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"weight": "model.safetensors"}}))
    assert checkpoint_schema(source) == {"weight": [2, 3]}
    index.write_text(json.dumps({"weight_map": {}}))
    with pytest.raises(ValueError, match="tensor-to-shard"):
        checkpoint_schema(source)


def test_actual_port_orders_fence_load_reset_and_never_resumes_failed_reset(tmp_path):
    async def run():
        value = worker(checkpoint(tmp_path, "base", b"base"))
        target = checkpoint(tmp_path, "target", b"target")
        events = []

        class Engine:
            output_processor = NS(request_states={})

            async def collective_rpc(self, method, args=()):
                events.append(method)
                if method == "request_consistency_bind":
                    return [bind_worker(value, *args)]
                if method == "rl_observation_state":
                    return [obs.worker_state(value)]
                return [reload_worker(value, *args)]

            async def pause_generation(self, **kwargs):
                assert kwargs == {"mode": "wait", "clear_cache": False}
                events.append("pause")

            async def reset_prefix_cache(self, **kwargs):
                assert kwargs == {"reset_running_requests": False, "reset_connector": True}
                events.append("reset")
                return False

            async def resume_generation(self):
                events.append("resume")

        port = VllmReloadPort(Engine(), "frontend")
        await port.initialize()
        gate = RequestConsistency(port, 1)
        request = ReloadRequest("load", str(target), obs.checkpoint_manifest(target)["content_sha256"], 1, 0)
        with pytest.raises(ConsistencyPoisoned, match="cache invalidation"):
            await gate.reload(request)
        assert events == [
            "request_consistency_bind",
            "rl_observation_state",
            "pause",
            "request_consistent_update_weights",
            "rl_observation_state",
            "reset",
        ]
        assert gate.status()["state"] == "poisoned"

    asyncio.run(run())


@pytest.mark.parametrize("fail_readback", [False, True])
def test_exact_readback_is_fenced_and_failure_prevents_resume(tmp_path, monkeypatch, fail_readback):
    monkeypatch.setenv("PRIME_RL_EXACT_WEIGHT_READBACK_DIR", str(tmp_path / "readback"))

    async def run():
        value = worker(checkpoint(tmp_path, "base", b"base"))
        target = checkpoint(tmp_path, "target", b"target")
        events = []

        class Engine:
            output_processor = NS(request_states={})
            paused = False

            async def collective_rpc(self, method, args=()):
                if method == "request_consistency_bind":
                    return [bind_worker(value, *args)]
                if method == "rl_observation_state":
                    return [obs.worker_state(value)]
                if method == "request_consistency_exact_readback":
                    expected, scope, output, kind = args
                    assert self.paused
                    assert expected == worker_consistency_state(value)
                    assert output.endswith(f"frontend/generation-{expected['generation']}")
                    if expected["generation"] == 0:
                        assert scope == "released_parent_upcast" and kind == "hf_export"
                    else:
                        assert scope == "post_update_fp32" and kind == "filesystem_broadcast"
                        if fail_readback:
                            raise ValueError("FP32 bytes differ")
                    events.append("readback")
                    return [
                        {
                            "status": "passed",
                            "before": expected,
                            "after": expected,
                            "scope": scope,
                            "artifact_kind": kind,
                        }
                    ]
                assert self.paused
                events.append("load")
                return [reload_worker(value, *args)]

            async def pause_generation(self, **kwargs):
                self.paused = True
                events.append("fence")

            async def reset_prefix_cache(self, **kwargs):
                events.append("reset")
                return True

            async def resume_generation(self):
                self.paused = False
                events.append("resume")

        engine = Engine()
        port = VllmReloadPort(engine, "frontend")
        await port.initialize()
        assert events == ["fence", "readback", "resume"]
        initial = obs.read_journals(tmp_path / "observations")
        linked = next(row for row in initial if row["event"] == "request_consistency_initialized")
        assert linked["payload"]["exact_weight_readback"]["scope"] == "released_parent_upcast"
        events.clear()
        gate = RequestConsistency(port, 1)
        request = ReloadRequest("load", str(target), obs.checkpoint_manifest(target)["content_sha256"], 1, 0)
        if fail_readback:
            with pytest.raises(ConsistencyPoisoned, match="FP32 bytes differ"):
                await gate.reload(request)
            assert events == ["fence", "load"] and engine.paused
        else:
            assert (await gate.reload(request))["status"] == "completed"
            assert events == ["fence", "load", "readback", "reset", "resume"]
            assert port.completed_load["exact_weight_readback"]["scope"] == "post_update_fp32"

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["schema", "fence", "load", "reset", "resume", "completion_record"])
@pytest.mark.parametrize("successful_reload", [False, True])
def test_durable_api_poison_rejects_interval_even_without_requests_or_physical_loads(
    tmp_path,
    monkeypatch,
    failure,
    successful_reload,
):
    import torch
    from safetensors.torch import save_file

    async def run():
        value = worker(checkpoint(tmp_path, "base", b"base"))
        target = checkpoint(tmp_path, "target", b"target")
        events, syncs = [], []
        actual_fsync = obs.os.fsync

        def durable(fd):
            syncs.append(fd)
            actual_fsync(fd)

        monkeypatch.setattr(obs.os, "fsync", durable)

        class Engine:
            output_processor = NS(request_states={})
            failure = None

            async def collective_rpc(self, method, args=()):
                if method == "request_consistency_bind":
                    return [bind_worker(value, *args)]
                if method == "rl_observation_state":
                    return [obs.worker_state(value)]
                assert method == "request_consistent_update_weights"
                return [reload_worker(value, *args)]

            async def pause_generation(self, **kwargs):
                events.append("fence")
                if self.failure == "fence":
                    raise RuntimeError("fence failed")

            async def reset_prefix_cache(self, **kwargs):
                events.append("reset")
                return self.failure != "reset"

            async def resume_generation(self):
                events.append("resume")
                if self.failure == "resume":
                    raise RuntimeError("resume failed")
                if self.failure == "completion_record":

                    def fail_write(data):
                        raise OSError("completion journal unavailable")

                    monkeypatch.setattr(obs._writer[1], "write", fail_write)

        engine = Engine()
        state = await initialize_native_app(engine, "request_drain")
        gate, owner = state.request_consistency, state.consistency_engine_id
        port = gate._port
        if successful_reload:
            request = ReloadRequest("successful", str(target), obs.checkpoint_manifest(target)["content_sha256"], 1, 0)
            assert (await gate.reload(request))["status"] == "completed"
        prior = obs.verify_consistency_chain(obs.read_journals(tmp_path / "observations"))
        previous = port.previous_reload_receipt
        engine.failure = failure
        if failure == "schema":
            target = checkpoint(tmp_path, "incomplete", b"target")
            save_file({"unexpected": torch.zeros(2, 3)}, str(target / "model.safetensors"))
        if failure == "load":

            def fail_load(path):
                with obs.observe_reload(value, path, value.model_runner.model):
                    raise RuntimeError("physical load failed")

            value.update_weights_from_path = fail_load
        before = obs.read_journals(tmp_path / "observations")
        request = ReloadRequest(
            "failed",
            str(target),
            obs.checkpoint_manifest(target)["content_sha256"],
            2 if successful_reload else 1,
            int(successful_reload),
        )
        with pytest.raises(ConsistencyPoisoned):
            await gate.reload(request)
        rows = obs.read_journals(tmp_path / "observations")
        failures = [row for row in rows if row["event"] == "request_consistency_poisoned"]
        if failure == "completion_record":
            assert not failures
            status = gate.status(reload_id="failed")
            assert status["state"] == "poisoned" and status["poison_receipt"] is None
            assert "completion journal unavailable" in status["poison_record_error"]
            assert status["current_generation"] == int(successful_reload)
            assert status["operation"]["result"]["status"] == "failed"
            assert port.previous_reload_receipt == previous
            assert "resume" in events
            assert not any(row["event"] == "request_consistent_reload_completed" for row in rows[len(before) :])
            with pytest.raises(ValueError, match="orphan or unacknowledged"):
                obs.verify_consistency_chain(rows)
            with pytest.raises(ConsistencyPoisoned):
                await gate.close(str(uuid.uuid4()), int(successful_reload))
            return
        assert len(failures) == 1
        row = failures[0]
        assert row["payload"] == {
            "weight_update_consistency": "request_drain",
            "engine_id": owner,
            "generation": int(successful_reload),
            "previous_reload_receipt": previous,
            "operation": "reload",
            "phase": {
                "schema": "loading",
                "fence": "fencing",
                "load": "loading",
                "reset": "resetting",
                "resume": "resuming",
            }[failure],
            "request": vars(request),
            "reason": row["payload"]["reason"],
        }
        assert row["payload"]["reason"]
        assert len(syncs) == 2
        assert gate.status()["poison_receipt"] == row["receipt"]
        assert gate.status()["poison_record_error"] is None
        assert not any(row["event"] == "request_started" for row in rows)
        if failure in {"schema", "fence"}:
            assert [row for row in rows[len(before) :] if row["event"].startswith("worker_load_")] == []
            assert worker_consistency_state(value)["generation"] == int(successful_reload)
        for verifier in (
            lambda: obs.verify_consistency_chain(rows),
            lambda: obs.verify_terminal_consistency(rows),
            lambda: obs.verify_terminal_consistency(rows, prior),
        ):
            with pytest.raises(ValueError, match="poisoned engine"):
                verifier()
        with pytest.raises(ConsistencyPoisoned):
            await gate.reload(request)
        with pytest.raises(ConsistencyPoisoned):
            await gate.close(str(uuid.uuid4()), int(successful_reload))
        assert len(obs.read_journals(tmp_path / "observations")) == len(rows)
        assert gate.status()["state"] == "poisoned"

    asyncio.run(run())


def test_route_default_deny_including_websockets():
    async def run():
        reached, messages = [], []

        async def app(scope, receive, send):
            reached.append((scope["method"], scope["path"]))

        async def send(message):
            messages.append(message)

        router = RequestConsistencyRoutes(app)
        for path in ("/v1/chat/completions", "/pause", "/resume", "/update_weights", "/unknown"):
            await router({"type": "http", "method": "POST", "path": path}, None, send)
        await router({"type": "websocket", "path": "/anything"}, None, send)
        assert not reached
        assert messages[-1] == {"type": "websocket.close", "code": 1008}
        await router({"type": "http", "method": "POST", "path": "/inference/v1/generate"}, None, send)
        assert reached == [("POST", "/inference/v1/generate")]

    asyncio.run(run())


@pytest.mark.parametrize("poisoned", [False, True])
def test_client_reconciles_transport_without_replaying_mutation(tmp_path, poisoned):
    async def run():
        target = checkpoint(tmp_path, "target", b"target")
        identity, posts, operation = str(uuid.uuid4()), [], {}

        def handler(request):
            if request.method == "POST":
                payload = json.loads(request.content)
                posts.append(payload)
                operation.update({key: value for key, value in payload.items() if key != "engine_id"})
                raise httpx.ReadError("response lost", request=request)
            state = {"mode": "request_drain", "engine_id": identity, "state": "open", "current_generation": 0}
            if operation:
                state["current_generation"] = 1
                if poisoned:
                    state["state"] = "poisoned"
                    state["error"] = "a later request exited without terminal output"
                state["operation"] = {
                    "request": dict(operation),
                    "result": {**operation, "status": "completed", "generation_before": 0, "generation_after": 1},
                }
            return httpx.Response(200, json=state)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://native") as client:
            protocol = RequestConsistencyClient(client)
            await protocol.initialize()
            if poisoned:
                with pytest.raises(RuntimeError, match="Unhealthy server"):
                    await protocol.reload(target, 1)
                assert protocol.generation == 0
            else:
                await protocol.reload(target, 1)
                assert protocol.generation == 1
            assert protocol.last_reload["engine_id"] == identity
        assert len(posts) == 1

    asyncio.run(run())


def test_client_rejects_mode_mismatch():
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"mode": "async"})),
            base_url="http://native",
        ) as client:
            with pytest.raises(ValueError, match="modes"):
                await RequestConsistencyClient(client).initialize()

    asyncio.run(run())


def native_serving_class():
    """Compile exact native methods; only vLLM types/engine are CPU substitutes."""
    source = Path(__file__).parents[3] / "src/prime_rl/inference/vllm/serving_tokens.py"
    tree = ast.parse(source.read_text())
    names = {"PrimeRlServingTokens", "_FinalOutputCapture"}
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
        + [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names],
        type_ignores=[],
    )

    class Response:
        pass

    class Parent:
        async def _check_model(self, request):
            return None

        def _maybe_get_adapters(self, request, **kwargs):
            return None

        def _base_request_id(self, raw, request_id):
            return request_id

        def _log_inputs(self, *args, **kwargs):
            pass

        def _get_data_parallel_rank(self, raw):
            return None

        def create_error_response(self, message):
            return NS(error=message)

        async def serve_tokens_full_generator(self, request, generator, *args):
            async for output in generator:
                pass
            return Response()

    async def client_set(raw):
        return True

    namespace = {
        "__file__": str(source),
        "ServingTokens": Parent,
        "cached_property": cached_property,
        "nullcontext": nullcontext,
        "GenerateResponse": Response,
        "PrimeRlGenerateResponse": Response,
        "RequestResponseMetadata": NS,
        "_client_set_max_tokens": client_set,
        "request_started": obs.request_started,
        "request_completed": obs.request_completed,
        "_build_usage": lambda output: None,
    }
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return namespace["PrimeRlServingTokens"]


@pytest.mark.parametrize("outcome", ["terminal", "cancel", "unfinished"])
def test_exact_native_generation_holds_lease_until_terminal_output(outcome, tmp_path):
    async def run():
        events, release, admitted = [], asyncio.Event(), asyncio.Event()
        generated_ids = []

        class Port:
            async def fence(self):
                events.append("fence")

            async def load(self, request):
                events.append("load")
                return 1

            async def reset_cache(self):
                events.append("reset")
                return True

            async def resume(self):
                events.append("resume")

        journal = VllmReloadPort(None, str(uuid.uuid4()))
        journal.previous_reload_receipt = "a" * 64
        gate = RequestConsistency(Port(), 1, on_poison=journal.record_poison)
        value = worker(checkpoint(tmp_path, "base", b"base"))

        class Engine:
            errored = False

            async def collective_rpc(self, method):
                assert method == "rl_observation_state"
                return [obs.worker_state(value)]

            async def generate(self, *args, **kwargs):
                generated_ids.append(args[2])
                admitted.set()
                await release.wait()
                yield NS(finished=outcome != "unfinished", outputs=[])

        serving = object.__new__(native_serving_class())
        serving.engine_client = Engine()
        serving.request_consistency = gate
        serving.consistency_engine_id = journal.owner
        serving.model_config = NS(enable_return_routed_experts=False, logprobs_mode="raw_logprobs")
        serving.models = NS(model_name=lambda lora: "model")
        serving.force_no_detokenize = False

        async def render(request, **kwargs):
            return [{"prompt_token_ids": request.token_ids}]

        serving.online_renderer = NS(preprocess_completion=render)
        request = NS(
            token_ids=[1],
            request_id="one",
            features=None,
            stream=False,
            kv_transfer_params=None,
            sampling_params=NS(),
            priority=0,
            cache_salt="0",
        )
        task = asyncio.create_task(serving.serve_tokens(request))
        await asyncio.wait_for(admitted.wait(), 1)
        reload = asyncio.create_task(gate.reload(ReloadRequest("id", "/model", "a" * 64, 1, 0)))
        await asyncio.sleep(0)
        assert not events
        if outcome == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(ConsistencyPoisoned):
                await reload
            assert not events
        else:
            release.set()
            if outcome == "unfinished":
                with pytest.raises(ConsistencyPoisoned):
                    await task
                with pytest.raises(ConsistencyPoisoned):
                    await reload
                assert not events
            else:
                await task
                assert (await reload)["generation_after"] == 1
                assert events == ["fence", "load", "reset", "resume"]
        rows = obs.read_journals(tmp_path / "observations")
        poisons = [row for row in rows if row["event"] == "request_consistency_poisoned"]
        if outcome == "terminal":
            assert not poisons
        else:
            assert len(poisons) == 1
            assert poisons[0]["payload"]["request"] == {"request_id": generated_ids[0]}
            starts = [row for row in rows if row["event"] == "request_started"]
            assert len(starts) == 1 and starts[0]["payload"]["request_id"] == generated_ids[0]
            assert generated_ids == ["generate-tokens-one"]

    asyncio.run(run())


def test_request_rejection_is_independent_of_observation():
    for field in ("stream", "features", "kv_transfer_params"):
        request = NS(stream=False, features=None, kv_transfer_params=None)
        setattr(request, field, True)
        with pytest.raises(ValueError):
            validate_token_request(request)


@pytest.mark.parametrize("mixed", ["mode", "engine"])
def test_observer_rejects_mixed_consistency_contracts(tmp_path, monkeypatch, mixed):
    monkeypatch.setenv(obs.ENV, str(tmp_path))
    monkeypatch.setenv(obs.ID_ENV, str(uuid.uuid4()))
    obs.emit(
        "request_started", request_id="first", weight_update_consistency="request_drain", consistency_engine_id="first"
    )
    obs.emit(
        "request_started",
        request_id="second",
        weight_update_consistency="async" if mixed == "mode" else "request_drain",
        consistency_engine_id="second",
    )
    with pytest.raises(ValueError, match="mix request consistency"):
        obs.verify(tmp_path)


def test_request_drain_runtime_requires_strict_journals_before_worker_binding(monkeypatch):
    monkeypatch.delenv("PRIME_RL_OBSERVATION_REQUIRED", raising=False)

    class Engine:
        async def collective_rpc(self, *args, **kwargs):
            pytest.fail("engine binding must not occur without required receipts")

    with pytest.raises(obs.ObservationError, match="REQUIRED"):
        asyncio.run(VllmReloadPort(Engine(), str(uuid.uuid4())).initialize())


def test_reconciliation_waits_for_registration_after_a_full_post_timeout(tmp_path):
    async def run():
        target = checkpoint(tmp_path, "target", b"target")
        identity, requests, payload, polls = str(uuid.uuid4()), [], {}, []

        async def handle(request):
            if request.method == "POST":
                requests.append(request)
                payload.update(json.loads(request.content))
                await asyncio.sleep(0.02)
                raise httpx.ReadTimeout("original POST timed out", request=request)
            state = {"mode": "request_drain", "engine_id": identity, "state": "open", "current_generation": 0}
            if payload:
                polls.append(request)
                if len(polls) == 1:
                    state["operation"] = None
                else:
                    operation = {key: value for key, value in payload.items() if key != "engine_id"}
                    state["current_generation"] = 1
                    state["operation"] = {
                        "request": operation,
                        "result": {**operation, "status": "completed", "generation_after": 1},
                    }
            return httpx.Response(200, json=state)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url="http://native") as client:
            protocol = RequestConsistencyClient(client, timeout_s=0.01, reconciliation_timeout_s=1)
            await protocol.initialize()
            await protocol.reload(target, 1)
        assert len(requests) == 1 and len(polls) == 2

    asyncio.run(run())


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), 0.0, -1.0])
def test_nonfinite_or_nonpositive_reconciliation_budget_rejected(timeout):
    with pytest.raises(ValueError):
        RequestConsistencyClient(None, reconciliation_timeout_s=timeout)
