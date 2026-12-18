import asyncio
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import httpx
import pytest
from openai import AsyncOpenAI

from prime_rl.utils.client import parse_prompt_logprobs, prefill_logprobs


class _FakeOpenAIClient:
    """Stand-in for ``AsyncOpenAI`` that captures the sole ``.post()`` call and
    returns a synthesized ``httpx.Response`` so ``cast_to=httpx.Response`` is
    handed back verbatim, mirroring the real SDK's short-circuit at
    ``AsyncAPIClient._process_response``."""

    def __init__(self, payload: dict):
        # Match what AsyncOpenAI exposes — prefill_logprobs reads ``str(openai.base_url)``.
        self.base_url = "http://fake-host:8000/v1"
        self._payload = payload
        self.calls: list[dict] = []

    async def post(self, url, *, cast_to, body):
        self.calls.append({"url": url, "cast_to": cast_to, "body": body})
        request = httpx.Request("POST", url, json=body)
        return httpx.Response(
            status_code=200,
            content=json.dumps(self._payload).encode(),
            request=request,
        )


def test_prefill_logprobs_uses_inference_generate():
    async def _run():
        fake_openai = _FakeOpenAIClient(
            {
                "request_id": "gen-test",
                "choices": [],
                # Upstream wire shape: list[dict[token_id, Logprob] | None]
                "prompt_logprobs": [None, {"11": {"logprob": -0.1}, "2": {"logprob": -0.7}}, {"3": {"logprob": -0.3}}],
                "kv_transfer_params": None,
            }
        )
        result = await prefill_logprobs(fake_openai, "ref-model", [1, 2, 3])

        assert result == [0.0, -0.7, -0.3]
        assert fake_openai.calls == [
            {
                "url": "http://fake-host:8000/inference/v1/generate",
                "cast_to": httpx.Response,
                "body": {
                    "model": "ref-model",
                    "token_ids": [1, 2, 3],
                    "sampling_params": {
                        "max_tokens": 1,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "prompt_logprobs": 1,
                    },
                },
            }
        ]

    asyncio.run(_run())


@pytest.mark.parametrize(
    "entry",
    [
        None,
        {},
        [],
        {"8": {"logprob": -1.0}},
        {"7": {}},
        {"7": None},
        {"7": {"logprob": True}},
        {"7": {"logprob": "-1.0"}},
        {"7": {"logprob": float("nan")}},
        {"7": {"logprob": float("inf")}},
        {"7": {"logprob": float("-inf")}},
        {"7": {"logprob": 0.1}},
    ],
)
def test_teacher_scores_reject_missing_wrong_or_invalid_probabilities(entry):
    with pytest.raises(ValueError, match="Teacher"):
        parse_prompt_logprobs([None, entry], [4, 7])


@pytest.mark.parametrize("entries", [None, {}, [], [None], [None, None, None]])
def test_teacher_scores_require_exact_requested_positions(entries):
    with pytest.raises(ValueError, match="exactly one entry"):
        parse_prompt_logprobs(entries, [4, 7])


@pytest.mark.parametrize("leading", [None, {}, {"4": {"logprob": -2}}])
def test_unscored_leading_position_has_explicit_zero_semantics(leading):
    result = parse_prompt_logprobs([leading, {"7": {"logprob": -1}}], [4, 7])
    assert result == ([0.0, -1.0] if not leading else [-2.0, -1.0])
    assert all(math.isfinite(value) for value in result)


@pytest.mark.parametrize("tokens", [[], [True], [-1], [1.5]])
def test_invalid_input_token_ids_fail_before_request(tokens):
    client = _FakeOpenAIClient({})
    with pytest.raises(ValueError, match="token IDs"):
        asyncio.run(prefill_logprobs(client, "teacher", tokens))
    assert client.calls == []


@pytest.fixture
def teacher_server():
    requests, responses = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            body = json.dumps(responses.pop(0)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests, responses
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.parametrize("malformed", [False, True])
def test_teacher_http_roundtrip_uses_real_sdk_and_strict_response_contract(teacher_server, malformed):
    url, requests, responses = teacher_server
    responses.append({"prompt_logprobs": [None, {"99": {"logprob": -0.1}, "7": {"logprob": -2.0}}]})
    if malformed:
        responses[0]["prompt_logprobs"].pop()

    async def call():
        async with AsyncOpenAI(base_url=url, api_key="synthetic", max_retries=0) as client:
            return await prefill_logprobs(client, "frozen-teacher", [4, 7])

    if malformed:
        with pytest.raises(ValueError, match="exactly one entry"):
            asyncio.run(call())
    else:
        assert asyncio.run(call()) == [0.0, -2.0]
    assert requests == [
        (
            "/inference/v1/generate",
            {
                "model": "frozen-teacher",
                "token_ids": [4, 7],
                "sampling_params": {"max_tokens": 1, "temperature": 1.0, "top_p": 1.0, "prompt_logprobs": 1},
            },
        )
    ]


def test_teacher_error_envelope_never_becomes_an_empty_score():
    for response in ([], {"error": "teacher unavailable"}):
        with pytest.raises(ValueError, match="Teacher"):
            asyncio.run(prefill_logprobs(_FakeOpenAIClient(response), "teacher", [4, 7]))
