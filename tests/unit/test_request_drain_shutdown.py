"""Native terminal admission, dispatcher tails and watcher transaction boundaries."""

import ast
import asyncio
import uuid
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
import pytest
from fastapi import APIRouter, FastAPI, HTTPException, Request

from prime_rl.inference.request_consistency import RequestConsistencyRoutes, VllmReloadPort
from prime_rl.orchestrator.dispatcher import RolloutDispatcher
from prime_rl.orchestrator.watcher import WeightWatcher
from prime_rl.utils import rl_observation as obs
from prime_rl.utils.request_consistency import (
    ConsistencyClosed,
    ConsistencyPoisoned,
    ReloadConflict,
    RequestConsistency,
)
from prime_rl.utils.request_consistency_client import RequestConsistencyClient
from tests.unit.test_request_consistency import QueuedEngine, advance_until, operation, request, turns


def test_close_finishes_admitted_work_but_never_loads_or_reopens_after_admin_disconnect():
    async def scenario():
        engine, receipts = QueuedEngine(), []
        gate = RequestConsistency(engine, 1, on_close=lambda *args: receipts.append(args) or "a" * 64)
        active = asyncio.create_task(request(gate, engine, "admitted"))
        await turns()
        close_id = str(uuid.uuid4())
        caller = asyncio.create_task(gate.close(close_id, 0))
        await turns()
        assert gate.status()["state"] == "closing"
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        with pytest.raises(ConsistencyClosed):
            async with gate.request():
                pytest.fail("admission reopened")
        with pytest.raises(ConsistencyClosed):
            await gate.reload(operation())
        assert not receipts and not engine.events
        await advance_until(engine, active)
        result = await gate.close(close_id, 0)
        assert result == await gate.close(close_id, 0)
        assert result["status"] == "closed" and result["generation"] == 0
        assert engine.events == ["fence"] and engine.generation == 0
        assert receipts == [(close_id, 0)]
        with pytest.raises(ReloadConflict):
            await gate.close(str(uuid.uuid4()), 0)
        assert gate.status(close_id=close_id)["close_operation"]["result"] == result
        assert gate.status()["close_operation"] is None

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["timeout", "fence", "journal"])
def test_accepted_close_failure_permanently_poisoned(failure):
    async def scenario():
        engine = QueuedEngine()

        def observer(*args):
            if failure == "journal":
                raise OSError("closure journal unavailable")
            return "a" * 64

        gate = RequestConsistency(engine, 0.02, on_close=observer)
        active = None
        if failure == "timeout":
            active = asyncio.create_task(request(gate, engine, "stalled"))
            await turns()
        if failure == "fence":
            engine.fail = "fence"
        with pytest.raises(ConsistencyPoisoned):
            await gate.close(str(uuid.uuid4()), 0)
        assert gate.status()["state"] == "poisoned"
        with pytest.raises(ConsistencyPoisoned):
            async with gate.request():
                pytest.fail("failed close reopened admission")
        if active is not None:
            await advance_until(engine, active)
        assert "load" not in engine.events and "resume" not in engine.events

    asyncio.run(scenario())


def test_close_conflict_during_reload_changes_nothing_and_can_close_after_ack():
    async def scenario():
        engine = QueuedEngine()
        engine.allow_load.clear()
        gate = RequestConsistency(engine, 1, on_close=lambda *args: "a" * 64)
        reload = asyncio.create_task(gate.reload(operation()))
        await engine.loading.wait()
        before = gate.status()
        with pytest.raises(ReloadConflict):
            await gate.close(str(uuid.uuid4()), 0)
        assert gate.status() == before
        engine.allow_load.set()
        await reload
        with pytest.raises(ReloadConflict):
            await gate.close(str(uuid.uuid4()), 0)
        assert gate.status()["state"] == "open"
        assert (await gate.close(str(uuid.uuid4()), 1))["generation"] == 1
        assert engine.events == ["fence", "load", "reset", "resume", "fence"]

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", [False, True])
def test_async_native_close_is_awaited_after_fence_and_failure_never_reopens(failure):
    async def scenario():
        engine = QueuedEngine()
        entered, release = asyncio.Event(), asyncio.Event()

        async def close_owner(close_id, generation):
            assert engine.events == ["fence"] and generation == 0
            entered.set()
            await release.wait()
            if failure:
                raise ValueError("adapter ownership changed")
            return "a" * 64

        gate = RequestConsistency(engine, 1, on_close=close_owner)
        close_id = str(uuid.uuid4())
        task = asyncio.create_task(gate.close(close_id, 0))
        await entered.wait()
        assert gate.status()["state"] == "closing" and not task.done()
        with pytest.raises(ConsistencyClosed):
            async with gate.request():
                pytest.fail("closing adapter admitted a request")
        release.set()
        if failure:
            with pytest.raises(ConsistencyPoisoned):
                await task
            assert gate.status()["state"] == "poisoned"
        else:
            result = await task
            assert result["status"] == "closed" and result["closure_receipt"] == "a" * 64
            assert await gate.close(close_id, 0) == result
        assert engine.events == ["fence"]

    asyncio.run(scenario())


def test_native_closure_journal_fsync_precedes_ack_and_failure_poisoned(tmp_path, monkeypatch):
    monkeypatch.setenv(obs.ENV, str(tmp_path))
    monkeypatch.setenv(obs.ID_ENV, str(uuid.uuid4()))
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")
    actual_fsync = obs.os.fsync
    calls = []

    def sync(fd):
        calls.append(fd)
        actual_fsync(fd)

    monkeypatch.setattr(obs.os, "fsync", sync)

    async def scenario():
        engine = QueuedEngine()
        port = VllmReloadPort(None, str(uuid.uuid4()))
        port.previous_reload_receipt = "b" * 64
        gate = RequestConsistency(engine, 1, on_close=port.record_close)
        result = await gate.close(str(uuid.uuid4()), 0)
        assert calls
        rows = obs.read_journals(tmp_path)
        assert rows[-1]["receipt"] == result["closure_receipt"]
        assert rows[-1]["payload"]["previous_reload_receipt"] == "b" * 64
        assert "workers" not in rows[-1]["payload"]

        def fail(fd):
            raise OSError("fsync failed")

        monkeypatch.setattr(obs.os, "fsync", fail)
        failed = RequestConsistency(QueuedEngine(), 1, on_close=port.record_close)
        with pytest.raises(ConsistencyPoisoned, match="fsync failed"):
            await failed.close(str(uuid.uuid4()), 0)
        assert failed.status()["state"] == "poisoned"
        with pytest.raises(ValueError, match="closed file"):
            obs.emit("cannot_continue_a_failed_journal")

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["request", "close_timeout", "close_fence", "close_record"])
def test_terminal_uncertainty_records_one_durable_poison_with_original_identity(tmp_path, monkeypatch, failure):
    monkeypatch.setenv(obs.ENV, str(tmp_path))
    monkeypatch.setenv(obs.ID_ENV, str(uuid.uuid4()))
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")

    async def scenario():
        engine = QueuedEngine()
        port = VllmReloadPort(None, str(uuid.uuid4()))
        port.previous_reload_receipt = "b" * 64

        def close(*args):
            if failure == "close_record":
                raise OSError("closure unavailable")
            return port.record_close(*args)

        gate = RequestConsistency(engine, 0.01, on_close=close, on_poison=port.record_poison)
        entered = asyncio.Event()

        async def pending(identity):
            async with gate.request(request_id=identity) as lease:
                lease.mark_submitted()
                entered.set()
                await asyncio.Event().wait()

        active = None
        close_id = str(uuid.uuid4())
        if failure in {"request", "close_timeout"}:
            active = asyncio.create_task(pending("admitted-request"))
            await entered.wait()
        if failure == "request":
            active.cancel()
            with pytest.raises(asyncio.CancelledError):
                await active
        else:
            if failure == "close_fence":
                engine.fail = "fence"
            with pytest.raises(ConsistencyPoisoned):
                await gate.close(close_id, 0)
        if active is not None and not active.done():
            active.cancel()
            with pytest.raises(asyncio.CancelledError):
                await active
        rows = obs.read_journals(tmp_path)
        assert len(rows) == 1
        poison = rows[0]
        assert poison["event"] == "request_consistency_poisoned"
        assert poison["payload"]["engine_id"] == port.owner
        assert poison["payload"]["previous_reload_receipt"] == "b" * 64
        assert poison["payload"]["generation"] == 0
        assert (
            poison["payload"]["phase"]
            == {
                "request": "awaiting_terminal",
                "close_timeout": "draining",
                "close_fence": "fencing",
                "close_record": "recording",
            }[failure]
        )
        assert poison["payload"]["request"] == (
            {"request_id": "admitted-request"}
            if failure == "request"
            else {"close_id": close_id, "expected_generation": 0}
        )
        assert gate.status()["poison_receipt"] == poison["receipt"]
        assert gate.status()["active_requests"] == 0
        with pytest.raises(ConsistencyPoisoned):
            async with gate.request():
                pytest.fail("poison reopened admission")
        with pytest.raises(ConsistencyPoisoned):
            await gate.close(close_id, 0)
        assert "load" not in engine.events and "resume" not in engine.events

    asyncio.run(scenario())


@pytest.mark.parametrize("recorder_failure", ["raise", "none", "cancel", "fsync"])
def test_poison_recorder_failure_stays_closed_without_success_receipt(tmp_path, monkeypatch, recorder_failure):
    monkeypatch.setenv(obs.ENV, str(tmp_path))
    monkeypatch.setenv(obs.ID_ENV, str(uuid.uuid4()))
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")

    async def scenario():
        engine = QueuedEngine()
        engine.fail = "fence"
        calls = []
        port = VllmReloadPort(None, str(uuid.uuid4()))
        port.previous_reload_receipt = "c" * 64

        def fail_sync(fd):
            raise OSError("poison fsync failed")

        def recorder(**kwargs):
            calls.append(kwargs)
            assert gate.status()["state"] == "poisoned"
            if recorder_failure == "raise":
                raise OSError("poison recorder failed")
            if recorder_failure == "cancel":
                raise asyncio.CancelledError()
            if recorder_failure == "fsync":
                monkeypatch.setattr(obs.os, "fsync", fail_sync)
                return port.record_poison(**kwargs)
            return None

        gate = RequestConsistency(engine, 1, on_close=port.record_close, on_poison=recorder)
        with pytest.raises(ConsistencyPoisoned, match="poison observation failed"):
            await gate.reload(operation())
        status = gate.status(reload_id="reload-1")
        assert status["operation"]["result"]["status"] == "failed"
        assert status["state"] == "poisoned" and status["poison_receipt"] is None
        assert status["poison_record_error"]
        with pytest.raises(ConsistencyPoisoned):
            await gate.close(str(uuid.uuid4()), 0)
        with pytest.raises(ConsistencyPoisoned):
            async with gate.request():
                pytest.fail("recorder failure reopened admission")
        assert len(calls) == 1
        assert engine.events == ["fence"]
        if recorder_failure == "fsync":
            with pytest.raises(ValueError, match="poisoned engine"):
                obs.verify_consistency_chain(obs.read_journals(tmp_path))

    asyncio.run(scenario())


def native_app(gate):
    router = APIRouter()
    source = (Path(__file__).parents[2] / "src/prime_rl/inference/vllm/server.py").read_text()
    selected = {"consistent_close", "consistency_status", "consistent_reload"}
    nodes = [
        node for node in ast.parse(source).body if isinstance(node, ast.AsyncFunctionDef) and node.name in selected
    ]
    namespace = {"router": router, "Request": Request, "HTTPException": HTTPException}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "native-server-routes", "exec"), namespace)
    app = FastAPI()
    app.state.request_consistency = gate
    app.state.consistency_engine_id = str(uuid.uuid4())
    app.include_router(router)
    app.add_middleware(RequestConsistencyRoutes)
    return app


def test_real_native_close_routes_and_client_reconcile_lost_reply_once():
    async def scenario():
        engine = QueuedEngine()
        gate = RequestConsistency(engine, 1, on_close=lambda *args: "a" * 64)
        app = native_app(gate)

        class LoseReply(httpx.AsyncBaseTransport):
            def __init__(self):
                self.inner = httpx.ASGITransport(app=app)
                self.posts = 0

            async def handle_async_request(self, request):
                response = await self.inner.handle_async_request(request)
                if request.method == "POST":
                    self.posts += 1
                    await response.aread()
                    await response.aclose()
                    raise httpx.ReadError("lost completed close response", request=request)
                return response

        transport = LoseReply()
        async with httpx.AsyncClient(transport=transport, base_url="http://native") as http:
            client = RequestConsistencyClient(http)
            await client.initialize()
            result = await client.close(1)
            assert result["engine_id"] == app.state.consistency_engine_id
            assert result["closure_receipt"] == "a" * 64
            assert transport.posts == 1 and engine.events == ["fence"]
            with pytest.raises(RuntimeError, match="already attempted"):
                await client.close(1)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://native") as http:
            bad = {**client.last_close, "engine_id": str(uuid.uuid4())}
            assert (await http.post("/consistent/close", json=bad)).status_code == 409
            assert (await http.get("/consistent/close")).status_code == 409

    asyncio.run(scenario())


def test_dispatcher_ack_waits_for_emission_even_when_inflight_empty():
    async def scenario():
        dispatcher = object.__new__(RolloutDispatcher)
        dispatcher.stopped = asyncio.Event()
        dispatcher.drain_requested = False
        dispatcher.producer_done = asyncio.Event()
        dispatcher.drain_failure = None
        dispatcher.train_scheduling_disabled = False
        dispatcher.eval_source, dispatcher.groups = None, {}
        dispatcher.out_q = asyncio.Queue(maxsize=1)
        dispatcher.out_q.put_nowait("already emitted")
        completed = asyncio.create_task(asyncio.sleep(0))
        await completed
        dispatcher.inflight = {completed: object()}
        entered = asyncio.Event()

        async def fill():
            pass

        async def emit(task):
            dispatcher.inflight.pop(task)
            entered.set()
            await dispatcher.out_q.put("tail")

        dispatcher.fill_inflight = fill
        dispatcher.handle_completed_rollout = emit
        task = asyncio.create_task(dispatcher.start())
        await entered.wait()
        dispatcher.request_drain()
        await turns()
        assert not dispatcher.inflight and not dispatcher.producer_done.is_set()
        assert await dispatcher.out_q.get() == "already emitted"
        await task
        assert dispatcher.producer_done.is_set()
        assert await dispatcher.out_q.get() == "tail"
        assert dispatcher.out_q.empty()

    asyncio.run(scenario())


@pytest.mark.parametrize("group_scoring", [False, True])
def test_dispatcher_stops_scheduling_after_suspended_rate_limit_without_permit_leak(group_scoring):
    async def scenario():
        dispatcher = object.__new__(RolloutDispatcher)
        dispatcher.drain_requested = False
        dispatcher.producer_done = asyncio.Event()
        dispatcher.train_scheduling_disabled = False
        dispatcher.inflight_permits = 0
        dispatcher.inflight = {}
        started, proceed = asyncio.Event(), asyncio.Event()

        async def acquire():
            started.set()
            await proceed.wait()

        dispatcher.rate_limiter = NS(acquire=acquire)
        dispatcher._train_pool_for = lambda name: (None, "policy", True)
        dispatcher.train_envs = NS(get=lambda name: NS(requires_group_scoring=group_scoring))
        gid = uuid.uuid4()
        group = NS(
            kind="train", env_name="test", pinned_client=object(), policy_version_at_start=0, rollouts_to_schedule=3
        )
        dispatcher.groups = {gid: group}
        scheduling = asyncio.create_task(dispatcher.schedule_group_rollout(gid, group))
        await started.wait()
        dispatcher.request_drain()
        proceed.set()
        assert await scheduling is False
        assert dispatcher.inflight_permits == 0 and not dispatcher.inflight
        assert group.rollouts_to_schedule == 3

    asyncio.run(scenario())


def test_watcher_stable_wait_can_stop_without_submitting_update(tmp_path):
    async def scenario():
        import prime_rl.orchestrator.watcher as module

        watcher = WeightWatcher(
            NS(output_dir=tmp_path, model=NS(client=NS(weight_update_consistency="request_drain"))),
            policy=NS(version=0),
            inference=None,
            observers=[],
            lora_name=None,
        )
        path = module.get_step_path(module.get_broadcast_dir(tmp_path), 1)
        path.mkdir(parents=True)
        task = asyncio.create_task(watcher.apply_policy_update(1))
        await turns()
        watcher.request_drain()
        await asyncio.wait_for(task, 1)
        assert watcher.update_count == 0 and watcher.policy.version == 0

    asyncio.run(scenario())


def test_watcher_joins_submitted_reload_without_cancelling_it(tmp_path):
    async def scenario():
        import prime_rl.orchestrator.watcher as module

        started, finish = asyncio.Event(), asyncio.Event()
        cancelled = []

        async def update(*args, **kwargs):
            started.set()
            try:
                await finish.wait()
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

        watcher = WeightWatcher(
            NS(output_dir=tmp_path, model=NS(client=NS(weight_update_consistency="request_drain"))),
            policy=NS(version=0),
            inference=NS(update_weights=update),
            observers=[],
            lora_name=None,
        )
        path = module.get_step_path(module.get_broadcast_dir(tmp_path), 1)
        path.mkdir(parents=True)
        (path / "STABLE").touch()
        watcher.task = asyncio.create_task(watcher.apply_policy_update(1))
        await started.wait()
        joined = asyncio.create_task(watcher.finish_drain())
        await turns()
        assert not joined.done() and not cancelled
        finish.set()
        await joined
        assert watcher.policy.version == 1 and watcher.update_count == 1 and not cancelled

    asyncio.run(scenario())


def native_orchestrator_method(name, namespace):
    source = (Path(__file__).parents[2] / "src/prime_rl/orchestrator/orchestrator.py").read_text()
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "Orchestrator")
    node = next(n for n in cls.body if isinstance(n, ast.AsyncFunctionDef) and n.name == name)
    namespace = {"asyncio": asyncio, "TrainBatch": object, **namespace}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "native-orchestrator", "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("strict", [False, True])
def test_final_shipment_is_terminal_cutoff_before_checkpoint_await(tmp_path, strict):
    import time

    async def scenario():
        arrived, release = asyncio.Event(), asyncio.Event()
        events = []

        async def send(batch):
            arrived.set()
            await release.wait()
            events.append("shipped")

        class CheckpointReached(Exception):
            pass

        async def checkpoint(step):
            events.append("checkpoint")
            raise CheckpointReached

        class Rollouts(list):
            @property
            def effective(self):
                return self

        row = NS(is_trainable=True, to_record=lambda: {"row": 1})
        dispatcher = object.__new__(RolloutDispatcher)
        dispatcher.drain_requested = dispatcher.train_scheduling_disabled = False
        watcher = NS(request_drain=lambda: events.append("watcher-stopping"))
        owner = NS(
            config=NS(max_steps=7, output_dir=tmp_path, model=NS(client=NS(request_drain_timeout_s=1))),
            progress=NS(step=7),
            last_batch_at=None,
            consecutive_empty_batches=0,
            request_drain=strict,
            draining=False,
            dispatcher=dispatcher,
            watcher=watcher,
            sender=NS(send=send),
            update_dispatch_gate=lambda: events.append("dispatch-gate"),
            maybe_save_ckpt=checkpoint,
            terminal_deadline=None,
        )
        logger = NS(info=lambda text: None, warning=lambda text: None)
        method = native_orchestrator_method(
            "finalize_train_batch",
            {
                "time": time,
                "get_logger": lambda: logger,
                "TrainingBatch": NS,
                "save_rollouts": lambda rows, path: path.write_text(str(rows)),
                "get_trace_path": lambda *args: tmp_path / "trace",
                "trim_process_memory": lambda: None,
            },
        )
        async with asyncio.timeout(None) as timer:
            owner.terminal_timeout = timer
            task = asyncio.create_task(method(owner, NS(samples=[object()], rollouts=Rollouts([row]))))
            await arrived.wait()
            assert not owner.draining and not dispatcher.drain_requested
            release.set()
            with pytest.raises(CheckpointReached):
                await task
            assert owner.progress.step == 8
            assert owner.draining == dispatcher.drain_requested == strict
            if strict:
                assert events == ["shipped", "watcher-stopping", "dispatch-gate", "checkpoint"]
                assert timer.when() == owner.terminal_deadline
            else:
                assert events == ["shipped", "dispatch-gate", "checkpoint"]
                assert timer.when() is None

    asyncio.run(scenario())


@pytest.mark.parametrize(("strict", "expected"), [(False, 0), (True, 1)])
def test_native_teardown_timeout_never_reports_strict_success(strict, expected):
    async def scenario():
        wait = asyncio.Event()
        logger = NS(warning=lambda text: None)

        async def wedged():
            await wait.wait()

        def exit_process(code):
            raise SystemExit(code)

        owner = NS(
            sender=None,
            dispatcher=NS(stop=wedged),
            request_drain=strict,
            terminal_closed=False,
            terminal_deadline=asyncio.get_running_loop().time() - 1,
        )
        stop = native_orchestrator_method(
            "stop",
            {
                "os": NS(_exit=exit_process),
                "get_logger": lambda: logger,
                "SHUTDOWN_TIMEOUT_S": 0.001,
            },
        )
        with pytest.raises(SystemExit) as caught:
            await stop(owner)
        assert caught.value.code == expected
        for task in asyncio.all_tasks() - {asyncio.current_task()}:
            task.cancel()

    asyncio.run(scenario())


def test_watcher_stop_during_observer_await_prevents_new_reload_submission(tmp_path):
    async def scenario():
        import prime_rl.orchestrator.watcher as module

        entered, release = asyncio.Event(), asyncio.Event()

        async def pending(step):
            entered.set()
            await release.wait()

        async def must_not_submit(*args, **kwargs):
            pytest.fail("watcher started a new reload after terminal scheduling closure")

        watcher = WeightWatcher(
            NS(output_dir=tmp_path, model=NS(client=NS(weight_update_consistency="request_drain"))),
            policy=NS(version=0),
            inference=NS(update_weights=must_not_submit),
            observers=[NS(on_version_pending=pending)],
            lora_name=None,
        )
        path = module.get_step_path(module.get_broadcast_dir(tmp_path), 1)
        path.mkdir(parents=True)
        (path / "STABLE").touch()
        watcher.task = asyncio.create_task(watcher.apply_policy_update(1))
        await entered.wait()
        watcher.request_drain()
        release.set()
        await watcher.finish_drain()
        assert watcher.update_count == 0 and watcher.policy.version == 0

    asyncio.run(scenario())


def test_tail_task_exception_fails_drain_and_retains_error_rollout():
    async def scenario():
        dispatcher = object.__new__(RolloutDispatcher)
        dispatcher.drain_requested = True
        dispatcher.drain_failure = None
        dispatcher.inflight_permits = 1
        dispatcher.metrics = NS(record_error=lambda **kwargs: None)
        gid = uuid.uuid4()
        meta = NS(group_id=gid, rollout_count=1, kind="train", env_name="test")
        dispatcher.groups = {gid: NS(task_idx=0)}

        async def failed():
            raise RuntimeError("tail failed")

        task = asyncio.create_task(failed())
        await turns()
        dispatcher.inflight = {task: meta}
        emitted = []

        async def emit(meta, group, rollout):
            emitted.append(rollout)

        dispatcher.emit_rollout = emit
        await dispatcher.handle_completed_rollout(task)
        assert "tail failed" in dispatcher.drain_failure
        assert len(emitted) == 1 and emitted[0].has_error
        assert dispatcher.inflight_permits == 0

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "fault", [None, "no_final_batch", "tail_failure", "missing_ack", "watcher_timeout", "close_timeout"]
)
@pytest.mark.parametrize("recovery_mode", [False, True])
def test_orchestrator_terminal_path_requires_join_and_durable_ack(monkeypatch, fault, recovery_mode):
    import sys
    import time

    async def scenario():
        events, tasks, errors = [], [], []
        checkpoint_saves = []

        async def noop():
            pass

        async def wait_forever():
            tasks.append(asyncio.current_task())
            await asyncio.Event().wait()

        async def main_loop():
            if fault != "no_final_batch":
                owner.terminal_deadline = asyncio.get_running_loop().time() + 0.03
                owner.terminal_timeout.reschedule(owner.terminal_deadline)

        async def finish():
            events.append("joined")
            if fault == "watcher_timeout":
                await asyncio.Event().wait()
            if fault == "tail_failure":
                owner.dispatcher.drain_failure = "tail failed while joining"

        closure = {"engine_id": "engine", "close_id": "close", "generation": 2, "closure_receipt": "a" * 64}

        async def close(remaining):
            assert 0 < remaining <= 0.03
            events.append("closed")
            if fault == "close_timeout":
                await asyncio.Event().wait()
            return closure

        async def stop():
            assert bool(errors) == (fault is not None)
            events.append("stopped")
            for task in owner.component_tasks + [owner.lag_task]:
                task.cancel()
            await asyncio.gather(*owner.component_tasks, owner.lag_task, return_exceptions=True)

        def emit(event, **payload):
            assert event == "request_consistency_close_acknowledged"
            assert payload == {"_durable": True, **closure}
            events.append("acknowledged")
            return "b" * 64

        monkeypatch.setattr(obs, "emit", emit)
        monkeypatch.setattr(obs, "audit", lambda action: None if fault == "missing_ack" else action())
        owner = NS(
            setup=noop,
            config=NS(max_steps=7),
            request_drain=True,
            lag_monitor=NS(run=wait_forever),
            periodic_logger=NS(start=noop),
            dispatcher=NS(start=wait_forever, drain_failure=None),
            watcher=NS(start=wait_forever, finish_drain=finish),
            policy_inference=NS(close_policy_requests=close),
            maybe_trigger_eval=lambda step: None,
            progress=NS(step=8),
            main_loop=main_loop,
            monitor=NS(save_final_summary=lambda: None),
            ckpt_manager=NS(save=lambda *args, **kwargs: checkpoint_saves.append(kwargs)),
            train_source=NS(state_dict=lambda: {"scope": "terminal checkpoint fixture"}),
            recovery={"mode": "fixture"} if recovery_mode else None,
            recovery_env_info=None,
            stop=stop,
            terminal_deadline=None,
            terminal_closed=False,
        )
        logger = NS(
            info=lambda text: None,
            success=lambda text: None,
            warning=lambda text: None,
            exception=lambda text: errors.append(sys.exc_info()[1]),
        )
        method = native_orchestrator_method(
            "start",
            {"time": time, "get_logger": lambda: logger, "format_time": str, "trim_process_memory": lambda: None},
        )
        if fault is None:
            await method(owner)
            assert owner.terminal_closed
            assert events == ["joined", "closed", "acknowledged", "stopped"]
        else:
            with pytest.raises(TimeoutError if fault.endswith("timeout") else RuntimeError):
                await method(owner)
            assert not owner.terminal_closed and events[-1] == "stopped"
            assert len(errors) == 1
            assert isinstance(errors[0], TimeoutError if fault.endswith("timeout") else RuntimeError)
            if fault in {"no_final_batch", "tail_failure", "watcher_timeout"}:
                assert "closed" not in events
            assert "acknowledged" not in events
        assert len(checkpoint_saves) == int(fault is None or not recovery_mode)

    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["failed_tail", "unacknowledged_producer", "queued_tail", "complete"])
def test_orchestrator_main_loop_requires_both_producer_ack_and_empty_queue(case):
    class TailConsumed(Exception):
        pass

    async def scenario():
        async def consumed():
            raise TailConsumed

        completed = asyncio.create_task(asyncio.sleep(0))
        await completed
        producer_done = asyncio.Event()
        if case in {"queued_tail", "complete"}:
            producer_done.set()
        dispatcher = NS(
            drain_failure="failed admitted work" if case == "failed_tail" else None,
            task=completed,
            producer_done=producer_done,
            out_q=NS(empty=lambda: case != "queued_tail", get=consumed),
        )
        owner = NS(request_drain=True, draining=True, stopped=asyncio.Event(), dispatcher=dispatcher)
        method = native_orchestrator_method("main_loop", {"get_logger": lambda: NS(info=lambda text: None)})
        if case == "complete":
            await method(owner)
            assert owner.stopped.is_set()
        else:
            with pytest.raises(TailConsumed if case == "queued_tail" else RuntimeError):
                await method(owner)
            assert not owner.stopped.is_set()

    asyncio.run(scenario())


def test_dispatcher_cancelled_during_drain_cannot_acknowledge_producer():
    async def scenario():
        entered = asyncio.Event()

        async def fill():
            entered.set()
            await asyncio.Event().wait()

        dispatcher = object.__new__(RolloutDispatcher)
        dispatcher.stopped = asyncio.Event()
        dispatcher.drain_requested, dispatcher.drain_failure = False, None
        dispatcher.train_scheduling_disabled = False
        dispatcher.producer_done = asyncio.Event()
        dispatcher.fill_inflight = fill
        task = asyncio.create_task(dispatcher.start())
        await entered.wait()
        dispatcher.request_drain()
        task.cancel()
        await task
        assert "cancelled" in dispatcher.drain_failure
        assert not dispatcher.producer_done.is_set()
        dispatcher.out_q = asyncio.Queue()
        owner = NS(request_drain=True, draining=True, stopped=asyncio.Event(), dispatcher=dispatcher)
        with pytest.raises(RuntimeError, match="cancelled"):
            await native_orchestrator_method("main_loop", {})(owner)

    asyncio.run(scenario())


@pytest.mark.parametrize("fault", ["cancel_before_drain", "cancel_during_drain", "reload_failure"])
def test_watcher_failure_survives_native_terminal_join(tmp_path, fault):
    async def scenario():
        entered, finish = asyncio.Event(), asyncio.Event()

        async def update(step):
            entered.set()
            await finish.wait()
            raise RuntimeError("submitted reload failed")

        watcher = WeightWatcher(
            NS(output_dir=tmp_path, model=NS(client=NS(weight_update_consistency="request_drain"))),
            policy=NS(version=0),
            inference=None,
            observers=[],
            lora_name=None,
        )
        watcher.compute_next_ckpt_step = lambda: 1
        watcher.apply_policy_update = update
        task = asyncio.create_task(watcher.start())
        await entered.wait()
        if fault == "reload_failure":
            finish.set()
        else:
            if fault == "cancel_during_drain":
                watcher.request_drain()
            task.cancel()
            await turns()
        with pytest.raises(RuntimeError if fault == "reload_failure" else asyncio.CancelledError):
            await watcher.finish_drain()
        assert watcher.update_count == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("fault", [None, "unbounded", "missing_observation"])
def test_strict_setup_materializes_timeout_and_rejects_missing_contract_before_model_work(monkeypatch, fault):
    from prime_rl.configs.shared import ClientConfig

    class ModelWorkReached(Exception):
        pass

    def model_work():
        raise ModelWorkReached

    monkeypatch.setenv(obs.ENV, "/unused/setup-only")
    monkeypatch.setenv(obs.ID_ENV, str(uuid.uuid4()))
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")
    if fault == "missing_observation":
        monkeypatch.delenv(obs.ENV)
    client = ClientConfig(weight_update_consistency="request_drain")
    owner = NS(request_drain=True, config=NS(max_steps=None if fault == "unbounded" else 7, model=NS(client=client)))
    method = native_orchestrator_method("setup", {"set_default_executor": model_work})
    expected = {"unbounded": ValueError, "missing_observation": obs.ObservationError}.get(fault, ModelWorkReached)
    with pytest.raises(expected):
        asyncio.run(method(owner))
    assert client.request_drain_timeout_s == 300.0


def test_successful_closure_has_independent_bounded_component_cleanup():
    async def scenario():
        async def noop():
            await asyncio.sleep(0)

        owner = NS(
            sender=None,
            dispatcher=NS(stop=noop),
            watcher=None,
            periodic_logger=None,
            lag_task=None,
            component_tasks=[],
            inference_metrics=None,
            policy_inference=None,
            train_envs=None,
            eval_envs=None,
            usage_reporter=None,
            request_drain=True,
            terminal_closed=True,
            terminal_deadline=asyncio.get_running_loop().time() - 1,
        )
        method = native_orchestrator_method("stop", {"SHUTDOWN_TIMEOUT_S": 0.1})
        await method(owner)

    asyncio.run(scenario())


@pytest.mark.parametrize("status", [409, 503, "lost_before_accept"])
def test_native_client_terminal_conflicts_and_unaccepted_loss_never_replay(status):
    async def scenario():
        posts, polls = [], []
        engine_id = str(uuid.uuid4())

        async def handle(request):
            if request.method == "POST":
                posts.append(request)
                if status == "lost_before_accept":
                    raise httpx.ReadError("lost before admission", request=request)
                return httpx.Response(status)
            polls.append(request)
            return httpx.Response(
                200,
                json={
                    "mode": "request_drain",
                    "engine_id": engine_id,
                    "state": "open",
                    "current_generation": 0,
                    "close_operation": None,
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url="http://native") as http:
            client = RequestConsistencyClient(http)
            await client.initialize()
            polls.clear()
            with pytest.raises(TimeoutError if status == "lost_before_accept" else httpx.HTTPStatusError):
                await client.close(0.02)
            assert len(posts) == 1
            assert bool(polls) == (status == "lost_before_accept")

    asyncio.run(scenario())


def test_off_policy_cancellation_during_drain_retains_markers_and_fails():
    async def scenario():
        task = asyncio.create_task(asyncio.Event().wait())
        await turns()
        gid = uuid.uuid4()
        meta = NS(group_id=gid, rollout_count=1, kind="train", env_name="test", off_policy_steps=0)
        dispatcher = object.__new__(RolloutDispatcher)
        dispatcher.drain_requested, dispatcher.drain_failure = True, None
        dispatcher.max_off_policy_steps = 0
        dispatcher.train_envs = NS(get=lambda name: NS(sampler=NS(samples_from_live_policy=True)))
        dispatcher.groups = {gid: NS(task_idx=1, rollouts_to_schedule=0)}
        dispatcher.inflight, dispatcher.inflight_permits = {task: meta}, 1
        dispatcher.metrics = NS(record_cancellation=lambda **kwargs: None)
        traces = []

        async def emit(meta, group, trace):
            traces.append(trace)

        dispatcher.emit_rollout = emit
        await dispatcher.on_version_pending(1)
        assert task.cancelled() and dispatcher.inflight_permits == 0
        assert "Off-policy cancellation" in dispatcher.drain_failure
        assert len(traces) == 1 and traces[0].has_error

    asyncio.run(scenario())
