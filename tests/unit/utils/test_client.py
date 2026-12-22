import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest
from renderers.client import generate
from verifiers.v1.clients.config import EvalClientConfig, TrainClientConfig, resolve_client
from verifiers.v1.legacy import LegacyEnvServer, _eval_client

from prime_rl.configs.shared import ClientConfig
from prime_rl.utils.client import _is_retryable_lora_error, load_lora_adapter, setup_clients


def test_is_retryable_lora_error_returns_true_for_404():
    response = MagicMock()
    response.status_code = 404
    error = httpx.HTTPStatusError("Not found", request=MagicMock(), response=response)
    assert _is_retryable_lora_error(error) is True


def test_is_retryable_lora_error_returns_true_for_500():
    response = MagicMock()
    response.status_code = 500
    error = httpx.HTTPStatusError("Server error", request=MagicMock(), response=response)
    assert _is_retryable_lora_error(error) is True


def test_is_retryable_lora_error_returns_false_for_400():
    response = MagicMock()
    response.status_code = 400
    error = httpx.HTTPStatusError("Bad request", request=MagicMock(), response=response)
    assert _is_retryable_lora_error(error) is False


def test_is_retryable_lora_error_returns_false_for_non_http_error():
    assert _is_retryable_lora_error(ValueError("some error")) is False


def test_load_lora_adapter_succeeds_on_first_attempt():
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_client.post.return_value = mock_response

    asyncio.run(load_lora_adapter([mock_client], "test-lora", Path("/test/path")))

    mock_client.post.assert_called_once_with(
        "/load_lora_adapter",
        json={"lora_name": "test-lora", "lora_path": "/test/path"},
        timeout=httpx.Timeout(connect=10.0, read=30.0, write=60.0, pool=10.0),
    )


def test_setup_clients_assigns_renderer_and_dp_rank_headers():
    from renderers import Qwen3VLRendererConfig

    client_config = ClientConfig(
        base_url=["http://worker-a:8000/v1"],
        api_key_var="PRIME_API_KEY",
        headers={"X-Test": "test"},
        dp_rank_count=2,
        extra_headers_from_state={"X-Session-ID": "session_id"},
    )

    renderer_settings = Qwen3VLRendererConfig()
    clients = setup_clients(
        client_config,
        client_type="renderer",
        renderer_config=renderer_settings,
    )

    assert [client.type for client in clients] == ["train", "train"]
    assert [client.renderer for client in clients] == [renderer_settings, renderer_settings]
    assert [client.renderer_model_name for client in clients] == [None, None]
    assert [client.base_url for client in clients] == ["http://worker-a:8000/v1"] * 2
    assert [client.headers["X-data-parallel-rank"] for client in clients] == ["0", "1"]
    assert clients[0].headers["X-Test"] == "test"


def test_setup_clients_assigns_renderer_model_name():
    from renderers import Qwen3VLRendererConfig

    client_config = ClientConfig(
        base_url=["http://worker-a:8000/v1"],
        api_key_var="PRIME_API_KEY",
    )

    clients = setup_clients(
        client_config,
        client_type="renderer",
        renderer_config=Qwen3VLRendererConfig(),
        renderer_model_name="Qwen/Qwen3-VL-4B-Instruct",
    )

    assert clients[0].renderer_model_name == "Qwen/Qwen3-VL-4B-Instruct"


def test_setup_clients_preserves_chat_client_defaults():
    client_config = ClientConfig(
        base_url=["http://worker-a:8000/v1"],
        api_key_var="PRIME_API_KEY",
    )

    clients = setup_clients(client_config)

    assert clients == [
        EvalClientConfig(
            api_key_var="PRIME_API_KEY",
            base_url="http://worker-a:8000/v1",
            headers={},
        )
    ]


def serving_transport(route, budget, url="http://127.0.0.1:8000/v1"):
    """Build the actual serialized v1 config and, where used, its legacy bridge."""
    renderer = route.endswith("train")
    authored = ClientConfig(base_url=[url], request_timeout_s=budget)
    config = setup_clients(authored, client_type="renderer" if renderer else "chat")[0]
    config_type = TrainClientConfig if renderer else EvalClientConfig
    config = config_type.model_validate_json(config.model_dump_json())
    if route == "legacy-eval-cli":
        return _eval_client(config, "cpu-fixture").client
    if route.startswith("legacy"):
        server = object.__new__(LegacyEnvServer)
        server._clients = {}
        client = server._v0_client(config, "cpu-fixture")
        assert server._v0_client(config, "cpu-fixture") is client
        return client.client
    client = resolve_client(config)
    return client.openai if renderer else client.http


@pytest.mark.parametrize("route", ["legacy-train", "legacy-eval", "legacy-eval-cli", "direct-train", "direct-eval"])
@pytest.mark.parametrize("budget", [None, 9600.0])
def test_serving_transport_uses_explicit_budget_and_preserves_ordinary_defaults(route, budget):
    async def check():
        transport = serving_transport(route, budget)
        try:
            if budget is not None:
                expected = httpx.Timeout(budget, connect=5.0)
            elif route.startswith("legacy"):
                expected = httpx.Timeout(3600.0, connect=5.0)
            elif route == "direct-train":
                expected = openai.DEFAULT_TIMEOUT
            else:
                expected = httpx.Timeout(None)
            assert transport.timeout.as_dict() == expected.as_dict()
        finally:
            await (transport.aclose() if isinstance(transport, httpx.AsyncClient) else transport.close())

    asyncio.run(check())


@pytest.mark.parametrize("route", ["legacy-train", "legacy-eval", "legacy-eval-cli", "direct-train", "direct-eval"])
def test_explicit_serving_budget_reaches_real_slow_http_socket(route):
    async def check():
        received, release = asyncio.Event(), asyncio.Event()
        handlers = []

        async def slow_response(reader, writer):
            handlers.append(asyncio.current_task())
            try:
                await reader.readuntil(b"\r\n\r\n")
                received.set()
                await release.wait()
            finally:
                writer.close()
                await writer.wait_closed()

        async with await asyncio.start_server(slow_response, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{port}/v1"
            transport = serving_transport(route, 0.05, url)
            try:
                # Isolate the per-operation budget. Production retry defaults are unchanged.
                if isinstance(transport, httpx.AsyncClient):
                    request = transport.post(url + "/inference/v1/generate", json={})
                    error = httpx.ReadTimeout
                else:
                    transport.max_retries = 0
                    request = (
                        generate(
                            client=transport,
                            renderer=SimpleNamespace(get_stop_token_ids=lambda: [4]),
                            messages=[],
                            model="cpu-fixture",
                            prompt_ids=[1, 2],
                            max_prompt_len=16,
                        )
                        if route.endswith("train")
                        else transport.post("/chat/completions", body={}, cast_to=object)
                    )
                    error = openai.APITimeoutError
                async with asyncio.timeout(2):
                    with pytest.raises(error):
                        await request
                assert received.is_set()
            finally:
                release.set()
                await (transport.aclose() if isinstance(transport, httpx.AsyncClient) else transport.close())
                await asyncio.gather(*handlers)

    asyncio.run(check())


@pytest.mark.parametrize("budget", [0, -1, float("inf"), float("nan")])
def test_invalid_http_budget_rejected_at_native_and_verifier_boundaries(budget):
    for model in (ClientConfig, TrainClientConfig, EvalClientConfig):
        with pytest.raises(ValueError):
            model(request_timeout_s=budget)


def test_static_replica_pool_updates_and_closes_every_engine(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from prime_rl.configs.shared import ClientConfig
    from prime_rl.utils import request_consistency_client
    from prime_rl.utils.client import StaticInferencePool

    calls = []

    def client(admin):
        url = str(admin.base_url)

        async def initialize():
            calls.append(("initialize", url))

        async def reload(directory, step, *, source):
            calls.append(("reload", url, str(directory), step))

        async def close(timeout):
            calls.append(("close", url, timeout))
            return {"engine_id": url, "closure_receipt": url + "closed"}

        return SimpleNamespace(initialize=initialize, reload=reload, close=close)

    monkeypatch.setattr(request_consistency_client, "RequestConsistencyClient", client)
    config = ClientConfig(
        base_url=["http://policy-a:8000/v1", "http://policy-b:8000/v1"],
        weight_update_consistency="request_drain",
        request_drain_replicas=2,
    )
    from prime_rl.utils import rl_observation

    monkeypatch.setattr(
        rl_observation, "checkpoint_manifest", lambda path: {"directory": str(path), "content_sha256": "a" * 64}
    )
    pool = StaticInferencePool(config, "/parent", train_client_type="renderer")

    async def exercise():
        await asyncio.gather(*(item.initialize() for item in pool._consistency))
        await pool.update_weights(Path("/weights/step1"), step=1)
        result = await pool.close_policy_requests(10)
        assert len(result["engines"]) == 2
        for admin in pool.admin_clients:
            await admin.aclose()
        await pool.stop()

    asyncio.run(exercise())
    assert [call[0] for call in calls].count("reload") == 2
    assert [call[0] for call in calls].count("close") == 2
    settled = []

    async def failed():
        raise ValueError("first replica failed")

    async def slow():
        await asyncio.sleep(0.01)
        settled.append(True)

    pool._consistency = [SimpleNamespace(close=failed), SimpleNamespace(close=slow)]
    try:
        asyncio.run(pool._settle_consistency("close"))
    except ExceptionGroup as error:
        assert len(error.exceptions) == 1 and settled == [True]
    else:
        raise AssertionError("Replica failure must fail the whole operation")


def test_single_consistency_failure_preserves_original_exception_type():
    from types import SimpleNamespace

    from prime_rl.utils.client import StaticInferencePool
    from prime_rl.utils.nccl_observation import TransportContract

    error = TimeoutError("original timeout detail")

    async def fail():
        raise error

    pool = object.__new__(StaticInferencePool)
    pool._transport = TransportContract()
    pool._consistency = [SimpleNamespace(close=fail)]
    try:
        asyncio.run(pool._settle_consistency("close"))
    except TimeoutError as actual:
        assert actual is error
    else:
        raise AssertionError("Single-client exception must not be wrapped")
