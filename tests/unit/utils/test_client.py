import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
from verifiers.v1.clients.config import EvalClientConfig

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
