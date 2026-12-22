"""Explicit client protocol for a single request-consistent native server."""

import asyncio
import math
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import httpx

from prime_rl.utils.request_consistency import ReloadRequest
from prime_rl.utils.rl_observation import checkpoint_manifest


class RequestConsistencyClient:
    def __init__(self, client, timeout_s=720.0, reconciliation_timeout_s=300.0):
        self.client = client
        self.timeout_s = timeout_s
        if any(
            isinstance(value, bool) or not math.isfinite(value) or value <= 0
            for value in (timeout_s, reconciliation_timeout_s)
        ):
            raise ValueError("Reload and reconciliation timeouts must be positive")
        self.reconciliation_timeout_s = reconciliation_timeout_s
        self.engine_id = None
        self.generation = None
        self.last_reload = None
        self.last_close = None

    async def initialize(self):
        response = await self.client.get("/consistent/status", timeout=30.0)
        response.raise_for_status()
        state = response.json()
        if state.get("mode") != "request_drain" or state.get("state") != "open" or state.get("current_generation") != 0:
            raise ValueError("Expected a fresh request_drain server; native client/server modes or generations differ")
        uuid.UUID(state["engine_id"])
        self.engine_id = state["engine_id"]
        self.generation = 0

    async def reload(self, weight_dir, step, *, source=None):
        if self.engine_id is None:
            raise RuntimeError("Request-consistent server readiness was not checked")
        source = source if source is not None else await asyncio.to_thread(checkpoint_manifest, weight_dir)
        if Path(source["directory"]) != Path(weight_dir).resolve():
            raise ValueError("Shared checkpoint manifest addresses a different directory")
        request = ReloadRequest(
            uuid.uuid4().hex, str(Path(weight_dir).resolve()), source["content_sha256"], step, self.generation
        )
        payload = {**asdict(request), "engine_id": self.engine_id}
        self.last_reload = dict(payload)
        try:
            response = await self.client.post("/consistent/reload", json=payload, timeout=self.timeout_s)
            response.raise_for_status()
            result = response.json()
        except httpx.TransportError:
            # Read-only reconciliation; never replay an ambiguous mutation.
            try:
                async with asyncio.timeout(self.reconciliation_timeout_s):
                    result = await self._wait_for_result(request, time.monotonic() + self.reconciliation_timeout_s)
            except TimeoutError as error:
                raise TimeoutError(
                    f"Unresolved reload {request.reload_id} on engine {self.engine_id}; "
                    f"inspect /consistent/status?reload_id={request.reload_id}"
                ) from error
        except httpx.HTTPStatusError as error:
            raise RuntimeError(
                f"Reload {request.reload_id} on engine {self.engine_id} failed: {error.response.text}"
            ) from error
        if (
            result.get("engine_id") != self.engine_id
            or result.get("mode") != "request_drain"
            or result.get("state") != "open"
            or any(result.get(key) != value for key, value in asdict(request).items())
            or result.get("status") != "completed"
            or result.get("generation_after") != self.generation + 1
            or result.get("current_generation") != self.generation + 1
        ):
            raise RuntimeError(f"Request-consistent reload did not complete for this identity: {result}")
        self.generation += 1

    async def _wait_for_result(self, request, deadline):
        identity = f"reload {request.reload_id} on engine {self.engine_id}"
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Unresolved {identity}; inspect /consistent/status?reload_id={request.reload_id}")
            try:
                response = await self.client.get(
                    "/consistent/status", params={"reload_id": request.reload_id}, timeout=min(30.0, remaining)
                )
            except httpx.TransportError:
                await asyncio.sleep(min(0.2, max(0, deadline - time.monotonic())))
                continue
            response.raise_for_status()
            state = response.json()
            operation = state.get("operation")
            if state.get("engine_id") != self.engine_id or state.get("mode") != "request_drain":
                raise RuntimeError(f"Ambiguous transport failure for {identity}; inspect /consistent/status")
            if state.get("state") == "poisoned" or state.get("error"):
                raise RuntimeError(f"Unhealthy server during reconciliation of {identity}: {state.get('error')}")
            if operation is None:
                await asyncio.sleep(min(0.2, max(0, deadline - time.monotonic())))
                continue
            if operation.get("request") != asdict(request):
                raise RuntimeError("Reload status belongs to another operation")
            if operation["result"] is not None:
                return {
                    **operation["result"],
                    "current_generation": state["current_generation"],
                    "engine_id": state["engine_id"],
                    "mode": state["mode"],
                    "state": state["state"],
                }
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Unresolved {identity}; inspect /consistent/status?reload_id={request.reload_id}")
            await asyncio.sleep(0.2)

    async def close(self, timeout_s):
        """Seal this policy endpoint; reconcile response loss without replaying POST."""
        if self.engine_id is None:
            raise RuntimeError("Request-consistent server readiness was not checked")
        if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Terminal close needs a positive remaining deadline")
        if self.last_close is not None:
            raise RuntimeError("Close already attempted; reconcile its retained identity instead of submitting again")
        payload = {"engine_id": self.engine_id, "close_id": str(uuid.uuid4()), "expected_generation": self.generation}
        self.last_close = dict(payload)
        deadline = time.monotonic() + timeout_s
        async with asyncio.timeout(timeout_s):
            try:
                response = await self.client.post("/consistent/close", json=payload, timeout=min(30.0, timeout_s))
                response.raise_for_status()
                result = response.json()
            except httpx.TransportError:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"Unresolved terminal close: {payload}")
                    try:
                        response = await self.client.get(
                            "/consistent/status", params={"close_id": payload["close_id"]}, timeout=min(30.0, remaining)
                        )
                    except httpx.TransportError:
                        await asyncio.sleep(min(0.2, max(0, deadline - time.monotonic())))
                        continue
                    response.raise_for_status()
                    state = response.json()
                    if state.get("engine_id") != self.engine_id or state.get("mode") != "request_drain":
                        raise RuntimeError("Terminal reconciliation reached a different engine")
                    if state.get("state") == "poisoned" or state.get("error"):
                        raise RuntimeError(f"Terminal close failed: {state}")
                    operation = state.get("close_operation")
                    if operation is not None:
                        if operation.get("request") != {
                            key: value for key, value in payload.items() if key != "engine_id"
                        }:
                            raise RuntimeError("Terminal close result belongs to another identity")
                        if operation.get("result") is not None:
                            result = {**operation["result"], "engine_id": state["engine_id"], "mode": state["mode"]}
                            break
                    await asyncio.sleep(min(0.2, max(0, deadline - time.monotonic())))
        if (
            result.get("mode") != "request_drain"
            or any(result.get(key) != value for key, value in payload.items())
            or result.get("status") != "closed"
            or result.get("generation") != self.generation
            or not isinstance(result.get("closure_receipt"), str)
            or len(result["closure_receipt"]) != 64
            or any(c not in "0123456789abcdef" for c in result["closure_receipt"])
        ):
            raise RuntimeError(f"Terminal close did not bind the acknowledged policy lifetime: {result}")
        return result
