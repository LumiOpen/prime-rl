"""Opt-in request leases and server-owned filesystem reload transactions.

One event loop and one API frontend own this service. The engine adapter must
prove its physical load and cache acknowledgments; this module owns ordering.
A poisoned service requires a fresh engine loaded from a complete checkpoint.
"""

import asyncio
import copy
import inspect
import math
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from typing import Protocol

from prime_rl.utils.nccl_observation import NCCLReloadRequest


class ConsistencyPoisoned(RuntimeError):
    """Engine state is ambiguous; an API-only restart is not recovery."""


class ReloadConflict(ValueError):
    """A reload identity, payload or expected generation conflicts."""


class InvalidReload(ValueError):
    """The requested operation is not a complete immutable identity."""


class ConsistencyClosed(RuntimeError):
    """This engine lifetime has permanently stopped accepting work."""


@dataclass(frozen=True)
class ReloadRequest:
    reload_id: str
    weight_dir: str
    checkpoint_sha256: str
    step: int
    expected_generation: int

    def __post_init__(self):
        for name in ("reload_id", "weight_dir"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise InvalidReload(f"{name} must be a nonempty string")
        if (
            type(self.checkpoint_sha256) is not str
            or len(self.checkpoint_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.checkpoint_sha256)
        ):
            raise InvalidReload("checkpoint_sha256 must be a lowercase SHA256 digest")
        if any(type(v) is not int or v < 0 for v in (self.step, self.expected_generation)):
            raise InvalidReload("step and expected_generation must be nonnegative integers")


class ReloadPort(Protocol):
    async def fence(self) -> None:
        """Prove no unexpected engine requests remain and pause it."""

    async def load(self, request: ReloadRequest) -> int:
        """Validate all physical completion receipts; return their generation."""

    async def reset_cache(self) -> bool:
        """Acknowledge complete invalidation of the supported request caches."""

    async def resume(self) -> None:
        """Resume the engine after the completed load and cache reset."""


class RequestLease:
    def __init__(self, request_id=None):
        self.request_id = request_id
        self._submitted = False
        self._terminal = False
        self._closed = False

    def mark_submitted(self) -> None:
        """Call before the first operation that may submit work to the engine."""
        if self._closed or self._submitted:
            raise RuntimeError("Request lease was already submitted or closed")
        self._submitted = True

    def mark_terminal(self) -> None:
        """Call only after observing native terminal output, never on abort enqueue."""
        if self._closed or not self._submitted or self._terminal:
            raise RuntimeError("Request lease has no outstanding submitted request")
        self._terminal = True


@dataclass
class _Operation:
    request: ReloadRequest | NCCLReloadRequest
    task: asyncio.Task | None = None
    result: dict | None = None


class RequestConsistency:
    def __init__(
        self,
        port: ReloadPort,
        drain_timeout_s: float,
        on_close: Callable | None = None,
        on_poison: Callable | None = None,
        transport: str = "filesystem",
    ):
        if isinstance(drain_timeout_s, bool) or not math.isfinite(drain_timeout_s) or drain_timeout_s <= 0:
            raise ValueError("drain_timeout_s must be finite and positive")
        self._port = port
        self._drain_timeout_s = drain_timeout_s
        self._condition = asyncio.Condition()
        self._readers = 0
        self._generation = 0
        self._state = "open"
        self._failure: str | None = None
        self._active: str | None = None
        self._operations: dict[str, _Operation] = {}
        self._cleanups: set[asyncio.Task] = set()
        self._on_close = on_close
        self._on_poison = on_poison
        self._poison_receipt: str | None = None
        self._poison_record_error: str | None = None
        self._closed = False
        self._close_request: dict | None = None
        self._close_task: asyncio.Task | None = None
        self._close_result: dict | None = None
        if transport not in {"filesystem", "nccl"}:
            raise ValueError("Unsupported request-consistency transport")
        self.transport = transport
        self._transport_request = None
        self._transport_task = None
        self._transport_result = None

    def _check_healthy(self):
        if self._failure is not None:
            raise ConsistencyPoisoned(self._failure)

    def _check_admission(self):
        self._check_healthy()
        if self._closed:
            raise ConsistencyClosed("Request-consistent engine admission is permanently closed")
        if self.transport == "nccl" and not (
            self._transport_result is not None and self._transport_result["status"] == "initialized"
        ):
            raise ReloadConflict("NCCL transport is not initialized for this engine lifetime")

    async def initialize_transport(self, request):
        async with self._condition:
            self._check_healthy()
            if (
                self.transport != "nccl"
                or self._transport_request is not None
                or self._generation != 0
                or self._active is not None
                or self._readers
                or self._closed
            ):
                raise ReloadConflict("Transport initialization requires a fresh idle NCCL engine, exactly once")
            self._transport_request = copy.deepcopy(request)
            self._active = "@transport_initialization"
            self._state = "initializing_transport"
            self._transport_task = asyncio.create_task(self._run_transport_init())
        result = await asyncio.shield(self._transport_task)
        if result["status"] != "initialized":
            raise ConsistencyPoisoned(result["error"])
        return copy.deepcopy(result)

    async def _run_transport_init(self):
        try:
            binding = await self._port.initialize_transport(copy.deepcopy(self._transport_request))
            async with self._condition:
                self._check_healthy()
                self._transport_result = {"status": "initialized", "binding": binding}
                self._state = "open"
        except (Exception, asyncio.CancelledError) as error:
            async with self._condition:
                self._poison(
                    f"NCCL initialization failed: {type(error).__name__}: {error}",
                    operation="transport_initialization",
                    phase="initializing_transport",
                    request=self._transport_request,
                )
                self._transport_result = {"status": "failed", "error": self._failure}
        async with self._condition:
            self._active = None
            self._condition.notify_all()
        return self._transport_result

    def _poison(self, reason, *, operation, phase, request=None):
        first = self._failure is None
        if first:
            self._failure = reason + "; restart the full engine from a complete checkpoint"
        self._state = "poisoned"
        self._condition.notify_all()
        if first and self._on_poison is not None:
            try:
                if self.transport == "nccl":
                    from prime_rl.utils.nccl_observation import fail_transfer_group

                    fail_transfer_group(reason)
                receipt = self._on_poison(
                    generation=self._generation,
                    operation=operation,
                    phase=phase,
                    request=request,
                    reason=reason,
                )
                if not isinstance(receipt, str) or not receipt:
                    raise ValueError("Native poison observer did not retain a failure receipt")
                self._poison_receipt = receipt
            except (Exception, asyncio.CancelledError) as error:
                # Admission stays poisoned even when its required journal is unavailable.
                self._poison_record_error = f"{type(error).__name__}: {error}"
                self._failure += "; poison observation failed: " + self._poison_record_error

    @asynccontextmanager
    async def request(self, request_id=None):
        async with self._condition:
            while self._active is not None:
                self._check_admission()
                await self._condition.wait()
            self._check_admission()
            lease = RequestLease(request_id)
            self._readers += 1
        returned = False
        try:
            yield lease
            returned = True
        finally:
            # Cleanup owns its task so repeated client cancellation cannot leak a
            # reader or permit a reload before an ambiguous request poisons it.
            cleanup = asyncio.create_task(self._release(lease))
            self._cleanups.add(cleanup)
            cleanup.add_done_callback(self._cleanups.discard)
            await asyncio.shield(cleanup)
            if returned and lease._submitted and not lease._terminal:
                self._check_healthy()

    async def _release(self, lease):
        async with self._condition:
            lease._closed = True
            if lease._submitted and not lease._terminal:
                self._poison(
                    "Submitted request exited without observed native terminal output",
                    operation="request",
                    phase="awaiting_terminal",
                    request={"request_id": lease.request_id},
                )
            self._readers -= 1
            self._condition.notify_all()

    async def reload(self, request: ReloadRequest | NCCLReloadRequest) -> dict:
        if not isinstance(request, (ReloadRequest, NCCLReloadRequest)):
            raise InvalidReload("Supply a ReloadRequest")
        if ("nccl" if isinstance(request, NCCLReloadRequest) else "filesystem") != self.transport:
            raise InvalidReload("Reload transport differs from the engine's launch-fixed transport")
        async with self._condition:
            self._check_healthy()
            operation = self._operations.get(request.reload_id)
            if operation is not None:
                if operation.request != request:
                    raise ReloadConflict("Reload ID already belongs to a different payload")
            else:
                self._check_admission()
                if self._active is not None:
                    raise ReloadConflict("Another reload is still active")
                if request.expected_generation != self._generation:
                    raise ReloadConflict("Expected generation differs from the current engine generation")
                operation = _Operation(request)
                self._operations[request.reload_id] = operation
                self._active = request.reload_id
                self._state = "draining"
                operation.task = asyncio.create_task(self._run(operation))
            task = operation.task
        result = await asyncio.shield(task)
        if result["status"] == "failed":
            raise ConsistencyPoisoned(result["error"])
        return {**copy.deepcopy(result), "current_generation": self._generation}

    def status(self, reload_id: str | None = None, close_id: str | None = None) -> dict:
        operation = self._operations.get(reload_id if reload_id is not None else self._active)
        result = {
            "mode": "request_drain",
            "state": self._state,
            "current_generation": self._generation,
            "active_requests": self._readers,
            "active_reload_id": self._active,
            "error": self._failure,
            "poison_receipt": self._poison_receipt,
            "poison_record_error": self._poison_record_error,
            "close_operation": None
            if self._close_request is None or self._close_request["close_id"] != close_id
            else {"request": copy.deepcopy(self._close_request), "result": copy.deepcopy(self._close_result)},
            "operation": None
            if operation is None
            else {
                "request": asdict(operation.request),
                "result": copy.deepcopy(operation.result),
            },
        }
        if self.transport == "nccl":
            result.update(
                transport="nccl",
                transport_initialization={
                    "request": copy.deepcopy(self._transport_request),
                    "result": copy.deepcopy(self._transport_result),
                },
            )
        return result

    async def close(self, close_id: str, expected_generation: int) -> dict:
        uuid.UUID(close_id)
        if type(expected_generation) is not int or expected_generation < 0:
            raise ValueError("Expected close generation must be a nonnegative integer")
        request = {"close_id": close_id, "expected_generation": expected_generation}
        async with self._condition:
            self._check_healthy()
            if self._close_request is not None:
                if request != self._close_request:
                    raise ReloadConflict("This engine already has a different terminal close identity")
            else:
                if self._active is not None or expected_generation != self._generation:
                    raise ReloadConflict("Close requires the acknowledged current generation with no active reload")
                if self._on_close is None:
                    raise ValueError("Terminal close requires a durable native closure observer")
                self._closed = True
                self._state = "closing"
                self._close_request = request
                self._close_task = asyncio.create_task(self._run_close())
                self._condition.notify_all()
            task = self._close_task
        result = await asyncio.shield(task)
        if result["status"] != "closed":
            raise ConsistencyPoisoned(result["error"])
        return copy.deepcopy(result)

    async def _run_close(self):
        phase = "draining"
        try:
            async with asyncio.timeout(self._drain_timeout_s):
                async with self._condition:
                    while self._readers:
                        self._check_healthy()
                        await self._condition.wait()
                    self._check_healthy()
                phase = "fencing"
                await self._port.fence()
                phase = "recording"
                receipt = self._on_close(self._close_request["close_id"], self._generation)
                if inspect.isawaitable(receipt):
                    receipt = await receipt
                if not isinstance(receipt, str) or not receipt:
                    raise ValueError("Native terminal observer did not retain a closure receipt")
                async with self._condition:
                    self._check_healthy()
                    self._state = "closed"
                    self._close_result = {
                        **self._close_request,
                        "status": "closed",
                        "generation": self._generation,
                        "closure_receipt": receipt,
                    }
        except (Exception, asyncio.CancelledError) as error:
            async with self._condition:
                self._poison(
                    f"Terminal close failed: {type(error).__name__}: {error}",
                    operation="close",
                    phase=phase,
                    request=dict(self._close_request),
                )
                self._close_result = {**self._close_request, "status": "failed", "error": self._failure}
        return copy.deepcopy(self._close_result)

    async def _drain(self) -> bool:
        try:
            async with asyncio.timeout(self._drain_timeout_s):
                async with self._condition:
                    while self._readers:
                        self._check_healthy()
                        await self._condition.wait()
                    self._check_healthy()
                    self._state = "fencing"
            return True
        except TimeoutError:
            return False

    async def _finish(self, operation, status, **extra):
        async with self._condition:
            result = {
                **asdict(operation.request),
                "status": status,
                "generation_before": operation.request.expected_generation,
                "generation_after": self._generation,
                **extra,
            }
            operation.result = result
            self._active = None
            if self._failure is None and not self._closed:
                self._state = "open"
            self._condition.notify_all()
            return result

    async def _run(self, operation):
        try:
            if not await self._drain():
                async with self._condition:
                    self._check_healthy()
                return await self._finish(operation, "not_started", reason="drain_timeout")
            await self._port.fence()
            self._state = "loading"
            generation = await self._port.load(operation.request)
            if type(generation) is not int or generation != operation.request.expected_generation + 1:
                raise ValueError("Physical load generation does not match the requested transition")
            self._state = "resetting"
            if await self._port.reset_cache() is not True:
                raise ValueError("Engine did not acknowledge cache invalidation")
            self._state = "resuming"
            await self._port.resume()
            self._generation = generation
            return await self._finish(operation, "completed")
        except (Exception, asyncio.CancelledError) as error:
            async with self._condition:
                self._poison(
                    f"Reload failed during {self._state}: {type(error).__name__}: {error}",
                    operation="reload",
                    phase=self._state,
                    request=asdict(operation.request),
                )
            return await self._finish(operation, "failed", error=self._failure)
