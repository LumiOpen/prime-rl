"""Native app composition against real FastAPI with a finalized middleware stack."""

import ast
import asyncio
import importlib
import inspect
from argparse import Namespace
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from prime_rl.inference.request_consistency import RequestConsistencyRoutes


@pytest.mark.parametrize("outcome", ["observed", "invalid_nonce", "timeout"])
def test_worker_identity_endpoint_runs_bounded_native_rpc(outcome):
    source = Path(__file__).resolve().parents[3] / "src/prime_rl/inference/vllm/server.py"
    node = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "worker_identity"
    )
    router = APIRouter()
    calls = []

    class Engine:
        async def collective_rpc(self, method, args):
            calls.append((method, args))
            if outcome == "timeout":
                await asyncio.sleep(1)
            return [{"nonce": args[0], "rank": 0}]

    namespace = {
        "router": router,
        "Request": Request,
        "asyncio": asyncio,
        "HTTPException": HTTPException,
        "JSONResponse": JSONResponse,
        "engine_client": lambda request: Engine(),
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    app = FastAPI()
    app.state.liveness_timeout_seconds = 0.01
    app.include_router(router)
    nonce = "bad" if outcome == "invalid_nonce" else "a" * 32
    with TestClient(app) as client:
        response = client.get("/worker_identity", params={"nonce": nonce})
    assert response.status_code == {"observed": 200, "invalid_nonce": 422, "timeout": 503}[outcome]
    if outcome == "invalid_nonce":
        assert calls == []
    else:
        assert calls == [("runtime_identity", (nonce,))]
    if outcome == "observed":
        assert response.json() == {"schema_version": 1, "nonce": nonce, "workers": [{"nonce": nonce, "rank": 0}]}


class ExistingMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        scope["existing_middleware"] = True
        await self.app(scope, receive, send)


@pytest.fixture
def builder():
    router = APIRouter()
    retained = []
    events = []

    @router.get("/consistent/status")
    async def status(request: Request):
        return {"custom_router": True, "state": request.app.state.marker}

    @router.post("/consistent/reload")
    async def reload():
        events.append("reload-route")
        return {"control_reached": True}

    @asynccontextmanager
    async def lifespan(app):
        events.append("startup")
        app.state.marker = "initialized"
        yield
        events.append("shutdown")

    def upstream(args, supported_tasks, model_config):
        app = FastAPI(lifespan=lifespan)
        app.state.args = args

        @app.get("/health")
        async def health(request: Request):
            return {"existing_middleware": request.scope.get("existing_middleware", False)}

        @app.post("/inference/v1/generate")
        async def generate():
            events.append("generate-route")
            return {"native_route_reached": True}

        @app.post("/v1/chat/completions")
        async def chat():
            events.append("chat-route")
            return {"chat_route_reached": True}

        # vLLM's documented dotted-path middleware hook precedes its bootstrap.
        for middleware in args.middleware:
            module_path, object_name = middleware.rsplit(".", 1)
            imported = getattr(importlib.import_module(module_path), object_name)
            assert inspect.isclass(imported)
            app.add_middleware(imported)
        app.middleware_stack = app.build_middleware_stack()
        retained.append((app, app.middleware_stack, args, supported_tasks, model_config))
        return app

    source = Path(__file__).resolve().parents[3] / "src/prime_rl/inference/vllm/server.py"
    node = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "custom_build_app"
    )
    namespace = {"Namespace": Namespace, "_original_build_app": upstream, "router": router}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["custom_build_app"], retained, events


@pytest.mark.parametrize("existing", [[], [__name__ + ".ExistingMiddleware"]])
def test_request_drain_installs_before_stack_finalization_without_mutating_args(builder, existing):
    build, retained, events = builder
    args = Namespace(weight_update_consistency="request_drain", middleware=existing, custom_option="preserved")
    original = vars(args).copy()
    model_config = object()
    app = build(args, ("generate",), model_config)
    assert app is retained[0][0]
    assert app.middleware_stack is retained[0][1]
    assert retained[0][2] is not args
    assert retained[0][3:] == (("generate",), model_config)
    assert vars(args) == original
    assert args.middleware is existing
    assert app.state.args.custom_option == "preserved"
    assert app.state.args.middleware == [
        *existing,
        "prime_rl.inference.request_consistency.RequestConsistencyRoutes",
    ]
    with pytest.raises(RuntimeError, match="Cannot add middleware"):
        app.add_middleware(RequestConsistencyRoutes)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"existing_middleware": bool(existing)}
        assert client.get("/consistent/status").json() == {"custom_router": True, "state": "initialized"}
        assert client.post("/inference/v1/generate").status_code == 200
        assert client.post("/consistent/reload").status_code == 200
        for path in ("/v1/chat/completions", "/pause", "/resume", "/update_weights", "/unknown"):
            assert client.post(path).status_code == 409
        assert client.get("/inference/v1/generate").status_code == 409
        with pytest.raises(WebSocketDisconnect) as caught:
            with client.websocket_connect("/inference/v1/generate"):
                pytest.fail("request_drain must deny websocket bypasses")
        assert caught.value.code == 1008
    assert events == ["startup", "generate-route", "reload-route", "shutdown"]
    # The same authored args can construct another independent application.
    second = build(args, ("generate",), model_config)
    assert second is not app and vars(args) == original
    assert second.state.args.middleware == app.state.args.middleware


def test_async_app_keeps_original_args_and_routes(builder):
    build, retained, events = builder
    args = Namespace(weight_update_consistency="async", middleware=[__name__ + ".ExistingMiddleware"])
    app = build(args, ("generate",))
    assert retained[0][2] is args
    assert app.middleware_stack is retained[0][1]
    with TestClient(app) as client:
        assert client.post("/v1/chat/completions").status_code == 200
        assert client.get("/health").json() == {"existing_middleware": True}
    assert events == ["startup", "chat-route", "shutdown"]
