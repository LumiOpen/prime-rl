"""Independent queued token/KV simulator for the opt-in request barrier."""

import asyncio
import uuid
from dataclasses import replace

import pytest

from prime_rl.utils.nccl_observation import NCCLReloadRequest
from prime_rl.utils.request_consistency import (
    ConsistencyPoisoned,
    InvalidReload,
    ReloadConflict,
    ReloadRequest,
    RequestConsistency,
)


def operation(identity="reload-1", generation=0):
    return ReloadRequest(identity, "/complete/checkpoint", "a" * 64, generation + 1, generation)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_nccl_transport_initialization_is_once_only_owned_and_reconcilable(failure):
    class Port:
        async def initialize_transport(self, request):
            await proceed.wait()
            if failure:
                raise RuntimeError("collective initialization failed")
            return {"rank": request["rank"]}

    proceed = asyncio.Event()
    gate = RequestConsistency(Port(), 1, transport="nccl")
    with pytest.raises(ReloadConflict, match="not initialized"):
        async with gate.request("too-early"):
            pytest.fail("must not admit a request before transport initialization")
    request = {"rank": 1, "owner": str(uuid.uuid4())}
    pending = asyncio.create_task(gate.initialize_transport(request))
    await turns()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert gate.status()["state"] == "initializing_transport"
    with pytest.raises(ReloadConflict, match="exactly once"):
        await gate.initialize_transport(request)
    proceed.set()
    await turns()
    state = gate.status()
    assert state["transport_initialization"]["request"] == request
    if failure:
        assert state["state"] == "poisoned"
        with pytest.raises(ConsistencyPoisoned):
            async with gate.request("failed"):
                pytest.fail("must not admit requests after group initialization failed")
    else:
        assert state["state"] == "open" and state["current_generation"] == 0
        assert state["transport_initialization"]["result"]["binding"] == {"rank": 1}
        with pytest.raises(ReloadConflict, match="exactly once"):
            await gate.initialize_transport(request)
        async with gate.request("ready"):
            pass


@pytest.mark.asyncio
async def test_engine_transport_never_accepts_a_reload_of_the_other_type():
    request = NCCLReloadRequest("reload", "/transfer", str(uuid.uuid4()), "a" * 64, 0, 0)
    with pytest.raises(InvalidReload, match="launch-fixed transport"):
        await RequestConsistency(object(), 1).reload(request)
    with pytest.raises(InvalidReload, match="launch-fixed transport"):
        await RequestConsistency(object(), 1, transport="nccl").reload(operation())


async def turns(count=5):
    for _ in range(count):
        await asyncio.sleep(0)


class QueuedEngine:
    """Model token and KV producers independently of service call ordering."""

    def __init__(self):
        self.generation = 0
        self.jobs = {}
        self.completed = []
        self.cache = {}
        self.paused = None
        self.events = []
        self.fail = None
        self.loading = asyncio.Event()
        self.allow_load = asyncio.Event()
        self.allow_load.set()
        self.deliver = asyncio.Event()
        self.deliver.set()
        self.max_concurrent = 0

    async def generate(self, name, state="waiting", length=4, prompt="same"):
        future = asyncio.get_running_loop().create_future()
        record = {
            "name": name,
            "state": state,
            "tokens": [],
            "kv": [],
            "length": length,
            "prompt": prompt,
            "future": future,
        }
        self.jobs[name] = record
        self.max_concurrent = max(self.max_concurrent, len(self.jobs))
        # Cancellation of the frontend does not establish native cancellation.
        await asyncio.shield(future)
        await self.deliver.wait()
        return record

    def tick(self):
        if self.paused == "keep":
            return
        for name, row in list(self.jobs.items()):
            if row["state"] != "running":
                if self.paused == "wait":
                    continue
                row["state"] = "running"
            if not row["kv"]:
                row["kv"] = list(self.cache.setdefault(row["prompt"], [self.generation]))
            row["tokens"].append(self.generation)
            row["kv"].append(self.generation)
            if len(row["tokens"]) == row["length"]:
                self.jobs.pop(name)
                self.completed.append(row)
                row["future"].set_result(None)

    async def fence(self):
        self.events.append("fence")
        if self.jobs or self.fail == "fence":
            raise RuntimeError("engine still has work")
        self.paused = "wait"

    async def load(self, request):
        self.events.append("load")
        self.loading.set()
        await self.allow_load.wait()
        # A failure may happen after a physical mutation.
        self.generation += 1
        if self.fail == "load":
            raise RuntimeError("partial load")
        return self.generation + 1 if self.fail == "generation" else self.generation

    async def reset_cache(self):
        self.events.append("reset")
        if self.fail == "reset":
            return False
        self.cache.clear()
        return True

    async def resume(self):
        self.events.append("resume")
        if self.fail == "resume":
            raise RuntimeError("resume failed")
        self.paused = None


def assert_single_generation(records):
    for row in records:
        assert len(set(row["tokens"] + row["kv"])) == 1, row


async def request(gate, engine, name, state="waiting", length=4):
    async with gate.request() as lease:
        lease.mark_submitted()
        row = await engine.generate(name, state, length)
        lease.mark_terminal()
        await turns(2)  # Completion snapshot remains protected after terminal output.
        return row


async def advance_until(engine, *tasks):
    async with asyncio.timeout(2):
        while not all(task.done() for task in tasks):
            engine.tick()
            await turns()
    return await asyncio.gather(*tasks)


def test_drain_waiting_running_preempted_and_delayed_final_output():
    async def scenario():
        engine = QueuedEngine()
        gate = RequestConsistency(engine, 1)
        old = [
            asyncio.create_task(request(gate, engine, name, state))
            for name, state in (("running", "running"), ("waiting", "waiting"), ("preempted", "preempted"))
        ]
        await turns()
        engine.tick()
        engine.jobs["preempted"]["state"] = "preempted"
        reload = asyncio.create_task(gate.reload(operation()))
        await turns()
        new = asyncio.create_task(request(gate, engine, "new"))
        await turns()
        assert gate.status()["state"] == "draining" and "new" not in engine.jobs
        assert engine.events == [] and engine.paused is None
        engine.deliver.clear()
        for _ in range(4):
            engine.tick()
            await turns()
        assert not engine.jobs and engine.events == []
        assert not reload.done()  # Native completion is not the final observer snapshot.
        engine.deliver.set()
        await advance_until(engine, *old, reload, new)
        assert_single_generation(engine.completed)
        assert all(set(row["tokens"] + row["kv"]) == {0} for row in engine.completed if row["name"] != "new")
        assert set(engine.completed[-1]["tokens"] + engine.completed[-1]["kv"]) == {1}
        assert engine.max_concurrent == 3
        assert engine.events == ["fence", "load", "reset", "resume"]
        assert gate.status()["current_generation"] == 1

    asyncio.run(scenario())


def test_writer_preference_survives_continuing_reader_arrivals():
    async def scenario():
        engine = QueuedEngine()
        gate = RequestConsistency(engine, 1)
        first = asyncio.create_task(request(gate, engine, "first", length=2))
        await turns()
        writer = asyncio.create_task(gate.reload(operation()))
        await turns()
        later = [asyncio.create_task(request(gate, engine, f"late-{n}")) for n in range(12)]
        await turns()
        assert list(engine.jobs) == ["first"]
        await advance_until(engine, first, writer, *later)
        assert_single_generation(engine.completed)
        assert all(set(row["tokens"]) == {1} for row in engine.completed[1:])

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["wait", "snapshot_only", "early_release"])
def test_independent_queue_oracle_catches_incomplete_request_mutants(mode):
    async def scenario():
        engine = QueuedEngine()
        tasks = [
            asyncio.create_task(engine.generate("running", "running")),
            asyncio.create_task(engine.generate("preempted", "preempted")),
        ]
        await turns()
        engine.tick()
        engine.jobs["preempted"]["state"] = "preempted"
        if mode == "wait":
            engine.paused = "wait"
            for _ in range(4):
                engine.tick()
            assert "preempted" in engine.jobs
        # All mutants load without a whole-request lease. Even successful cache
        # reset cannot remove already-produced output or live per-request KV.
        engine.generation += 1
        engine.cache.clear()
        engine.paused = None
        await advance_until(engine, *tasks)
        with pytest.raises(AssertionError):
            assert_single_generation(engine.completed)

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["fence", "load", "generation", "reset", "resume"])
def test_failure_poisons_admission_and_all_reload_ids_without_recovery(failure):
    async def scenario():
        engine = QueuedEngine()
        engine.fail = failure
        gate = RequestConsistency(engine, 1)
        with pytest.raises(ConsistencyPoisoned):
            await gate.reload(operation())
        assert gate.status()["state"] == "poisoned"
        assert gate.status()["current_generation"] == 0
        if failure != "resume":
            assert "resume" not in engine.events
        for identity in ("reload-1", "different"):
            with pytest.raises(ConsistencyPoisoned):
                await gate.reload(operation(identity))
        with pytest.raises(ConsistencyPoisoned):
            async with gate.request():
                pytest.fail("poisoned service admitted a request")
        assert gate.status("reload-1")["operation"]["result"]["status"] == "failed"

    asyncio.run(scenario())


def test_reset_is_required_even_when_logical_cache_salt_repeats():
    async def scenario():
        engine = QueuedEngine()
        gate = RequestConsistency(engine, 1)
        old = asyncio.create_task(request(gate, engine, "old"))
        await advance_until(engine, old)
        await gate.reload(operation())
        new = asyncio.create_task(request(gate, engine, "new"))
        await advance_until(engine, new)
        assert_single_generation(engine.completed)
        assert engine.completed[-1]["kv"] == [1] * 5

    asyncio.run(scenario())


@pytest.mark.parametrize("mutant", ["skip_reset", "ignore_failed_reset"])
def test_independent_cache_oracle_rejects_reset_mutants(mutant):
    async def scenario():
        engine = QueuedEngine()
        old = asyncio.create_task(engine.generate("old"))
        await advance_until(engine, old)
        engine.generation += 1
        if mutant == "ignore_failed_reset":
            engine.fail = "reset"
            assert await engine.reset_cache() is False
        new = asyncio.create_task(engine.generate("new"))
        await advance_until(engine, new)
        with pytest.raises(AssertionError):
            assert_single_generation(engine.completed)

    asyncio.run(scenario())


def test_drain_timeout_never_mutates_and_same_id_replays_not_started():
    async def scenario():
        engine = QueuedEngine()
        gate = RequestConsistency(engine, 0.02)
        async with gate.request():
            result = await gate.reload(operation())
            assert result["status"] == "not_started"
            assert result["generation_after"] == 0 and not engine.events
            assert await gate.reload(operation()) == result
            async with gate.request():
                pass
        assert (await gate.reload(operation("retry")))["status"] == "completed"
        assert engine.events.count("load") == 1

    asyncio.run(scenario())


def test_admin_disconnect_same_id_attach_conflicts_and_old_result_generation():
    async def scenario():
        engine = QueuedEngine()
        engine.allow_load.clear()
        gate = RequestConsistency(engine, 1)
        first = asyncio.create_task(gate.reload(operation()))
        await engine.loading.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        retry = asyncio.create_task(gate.reload(operation()))
        with pytest.raises(ReloadConflict):
            await gate.reload(operation("different"))
        for field, value in (
            ("weight_dir", "/other"),
            ("checkpoint_sha256", "b" * 64),
            ("step", 3),
            ("expected_generation", 9),
        ):
            with pytest.raises(ReloadConflict):
                await gate.reload(replace(operation(), **{field: value}))
        engine.allow_load.set()
        assert (await retry)["generation_after"] == 1
        assert engine.events.count("load") == 1
        await gate.reload(operation("next", 1))
        replay = await gate.reload(operation())
        assert replay["generation_after"] == 1 and replay["current_generation"] == 2
        replay["status"] = "fabricated"
        assert gate.status("reload-1")["operation"]["result"]["status"] == "completed"
        with pytest.raises(ReloadConflict):
            await gate.reload(operation("stale"))

    asyncio.run(scenario())


def test_cancel_before_admission_and_before_submit_is_safe():
    async def scenario():
        engine = QueuedEngine()
        engine.allow_load.clear()
        gate = RequestConsistency(engine, 1)
        writer = asyncio.create_task(gate.reload(operation()))
        await engine.loading.wait()
        waiting = asyncio.create_task(request(gate, engine, "waiting"))
        await turns()
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert gate.status()["active_requests"] == 0
        engine.allow_load.set()
        await writer
        with pytest.raises(ValueError):
            async with gate.request():
                raise ValueError("rejected before submission")
        assert gate.status()["state"] == "open"

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["cancel", "error", "missing_terminal"])
def test_submitted_exit_without_terminal_poisons_even_after_abort_enqueue(kind):
    async def scenario():
        engine = QueuedEngine()
        gate = RequestConsistency(engine, 1)
        ready = asyncio.Event()

        async def ambiguous():
            async with gate.request() as lease:
                lease.mark_submitted()
                ready.set()
                if kind == "error":
                    raise ValueError("error response after possible submission")
                if kind == "missing_terminal":
                    return
                await asyncio.Event().wait()

        task = asyncio.create_task(ambiguous())
        await ready.wait()
        if kind == "cancel":
            # An acknowledged enqueue does not acknowledge engine termination.
            engine.events.append("abort_enqueued")
            task.cancel()
        with pytest.raises((asyncio.CancelledError, ValueError, ConsistencyPoisoned)):
            await task
        assert gate.status()["state"] == "poisoned"
        assert gate.status()["active_requests"] == 0
        with pytest.raises(ConsistencyPoisoned):
            await gate.reload(operation())
        assert "load" not in engine.events

    asyncio.run(scenario())


def test_cancel_after_observed_terminal_still_finishes_lease_cleanup():
    async def scenario():
        gate = RequestConsistency(QueuedEngine(), 1)
        ready = asyncio.Event()

        async def complete():
            async with gate.request() as lease:
                lease.mark_submitted()
                lease.mark_terminal()
                ready.set()
                await asyncio.Event().wait()

        task = asyncio.create_task(complete())
        await ready.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert gate.status()["state"] == "open" and gate.status()["active_requests"] == 0
        assert (await gate.reload(operation()))["status"] == "completed"

    asyncio.run(scenario())


def test_ambiguous_reader_poisons_draining_writer_and_completed_id_replay():
    async def scenario():
        engine = QueuedEngine()
        gate = RequestConsistency(engine, 1)
        await gate.reload(operation())
        with pytest.raises(ConsistencyPoisoned):
            async with gate.request() as lease:
                lease.mark_submitted()
                writer = asyncio.create_task(gate.reload(operation("next", 1)))
                await turns()
        with pytest.raises(ConsistencyPoisoned):
            await writer
        with pytest.raises(ConsistencyPoisoned):
            await gate.reload(operation())
        assert gate.status("reload-1")["operation"]["result"]["status"] == "completed"
        assert engine.events.count("load") == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "field,value",
    [("reload_id", ""), ("weight_dir", " "), ("checkpoint_sha256", "bad"), ("step", -1), ("expected_generation", True)],
)
def test_incomplete_operation_identity_is_rejected(field, value):
    with pytest.raises(InvalidReload):
        replace(operation(), **{field: value})


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_invalid_drain_budget_is_rejected(timeout):
    with pytest.raises(ValueError):
        RequestConsistency(QueuedEngine(), timeout)


def test_lease_cannot_report_terminal_before_submission_or_be_reused():
    async def scenario():
        gate = RequestConsistency(QueuedEngine(), 1)
        async with gate.request() as lease:
            with pytest.raises(RuntimeError):
                lease.mark_terminal()
            lease.mark_submitted()
            lease.mark_terminal()
            with pytest.raises(RuntimeError):
                lease.mark_terminal()
            with pytest.raises(RuntimeError):
                lease.mark_submitted()
        with pytest.raises(RuntimeError):
            lease.mark_submitted()
        with pytest.raises(RuntimeError):
            lease.mark_terminal()
        assert gate.status()["state"] == "open"
        with pytest.raises(InvalidReload):
            await gate.reload({"reload_id": "unbound"})

    asyncio.run(scenario())


@pytest.mark.parametrize("mutation", ["skip_reset", "ignore_reset_failure", "resume_after_failed_load"])
def test_actual_core_mutants_fail_the_same_engine_evidence_oracle(monkeypatch, mutation):
    import inspect
    import sys
    import types

    from prime_rl.utils import request_consistency as original

    source = inspect.getsource(original)
    if mutation == "skip_reset":
        before, after = "if await self._port.reset_cache() is not True:", "if False:"
    elif mutation == "ignore_reset_failure":
        before, after = "if await self._port.reset_cache() is not True:", "if await self._port.reset_cache() is None:"
    else:
        before = 'except (Exception, asyncio.CancelledError) as error:\n            async with self._condition:\n                self._poison(\n                    f"Reload failed'
        after = before.replace(
            "            async with", "            await self._port.resume()\n            async with"
        )
    assert source.count(before) == 1
    variant = types.ModuleType("request_consistency_mutant")
    monkeypatch.setitem(sys.modules, variant.__name__, variant)
    exec(compile(source.replace(before, after), "<request-consistency-mutant>", "exec"), variant.__dict__)

    async def contract(module):
        engine = QueuedEngine()
        gate = module.RequestConsistency(engine, 1)
        old = asyncio.create_task(request(gate, engine, "old"))
        await advance_until(engine, old)
        op = module.ReloadRequest("reload", "/complete/checkpoint", "a" * 64, 1, 0)
        if mutation in {"ignore_reset_failure", "resume_after_failed_load"}:
            engine.fail = "reset" if mutation == "ignore_reset_failure" else "load"
            try:
                await gate.reload(op)
            except module.ConsistencyPoisoned:
                pass
            assert gate.status()["state"] == "poisoned"
            assert "resume" not in engine.events
        else:
            await gate.reload(op)
            new = asyncio.create_task(request(gate, engine, "new"))
            await advance_until(engine, new)
            assert_single_generation(engine.completed)

    asyncio.run(contract(original))
    with pytest.raises(AssertionError):
        asyncio.run(contract(variant))
