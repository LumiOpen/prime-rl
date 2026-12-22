import asyncio
import json
import time
from pathlib import Path

import pytest

from prime_rl.configs.orchestrator import EnvConfig
from prime_rl.orchestrator.envs import Env, Envs


@pytest.fixture
def fixture_path(monkeypatch):
    path = Path(__file__).parents[2] / "fixtures"
    monkeypatch.syspath_prepend(str(path))
    return path


def env(tmp_path, mode="healthy", *, workers=1, timeout=30, name=None):
    pids = tmp_path / (name or mode)
    pids.mkdir()
    return Env(
        EnvConfig(
            id="env_startup_fixture",
            name=name or mode,
            args={"mode": mode, "pid_directory": str(pids)},
            pool={"type": "static", "num_workers": workers},
            startup_timeout=timeout,
        )
    )


def assert_gone(directory):
    for record in directory.iterdir():
        path = Path(f"/proc/{record.name}/stat")
        try:
            fields = path.read_text().rsplit(") ", 1)[1].split()
        except FileNotFoundError:
            continue
        assert fields[0] == "Z" or fields[19] != json.loads(record.read_text())["start_ticks"]


def test_real_server_info_and_external_client_cleanup(fixture_path, tmp_path):
    async def run():
        owned = env(tmp_path)
        try:
            await owned.start(tmp_path / "logs")
            assert owned.num_tasks == 3
            child = owned._env_server_process
            external = Env(EnvConfig(id="env_startup_fixture", address=owned.env_client.address, startup_timeout=5))
            await external.start(tmp_path / "external")
            assert external.num_tasks == 3
            await external.close()
            assert child.is_alive()
        finally:
            await owned.close()
        assert not child.is_alive() and child.exitcode is not None
        assert_gone(tmp_path / "healthy")

    asyncio.run(run())


@pytest.mark.parametrize(
    "mode,match",
    [("load_failure", "deliberate taskset initialization failure"), ("die_in_info", "exited with code 23")],
)
def test_child_failure_before_and_after_address(fixture_path, tmp_path, mode, match):
    async def run():
        owned = env(tmp_path, mode, timeout=30)
        began = time.monotonic()
        with pytest.raises(RuntimeError, match=match):
            await owned.start(tmp_path / "logs")
        assert time.monotonic() - began < 20
        assert owned._env_server_process is None and owned._env_client is None
        assert_gone(tmp_path / mode)

    asyncio.run(run())


def test_real_pool_worker_initialization_failure_is_bounded(fixture_path, tmp_path):
    async def run():
        owned = env(tmp_path, "load_failure", workers=2, timeout=12)
        began = time.monotonic()
        with pytest.raises(RuntimeError, match="startup exceeded.*initialized worker"):
            await owned.start(tmp_path / "logs")
        assert 12 <= time.monotonic() - began < 25
        assert len(list((tmp_path / "load_failure").iterdir())) == 2
        assert_gone(tmp_path / "load_failure")
        assert owned._env_server_process is None and owned._env_client is None

    asyncio.run(run())


def test_cancelled_queue_wait_reaps_child_without_background_thread(fixture_path, tmp_path):
    async def run():
        owned = env(tmp_path, "slow")
        task = asyncio.create_task(owned.start(tmp_path / "logs"))
        deadline = time.monotonic() + 15
        while not list((tmp_path / "slow").iterdir()):
            assert time.monotonic() < deadline
            await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert owned._env_server_process is None
        assert_gone(tmp_path / "slow")

    began = time.monotonic()
    asyncio.run(run())
    assert time.monotonic() - began < 20


def test_partial_collection_startup_closes_prior_servers(fixture_path, tmp_path):
    async def run():
        healthy = env(tmp_path, name="first")
        broken = env(tmp_path, "load_failure", name="second")
        collection = Envs([healthy, broken])
        with pytest.raises(RuntimeError, match="initialization failure"):
            await collection.start(tmp_path / "logs")
        assert all(item._env_server_process is None and item._env_client is None for item in collection)
        assert_gone(tmp_path / "first")
        assert_gone(tmp_path / "second")

    asyncio.run(run())


def test_four_unresponsive_pool_workers_are_stopped_without_external_owners(fixture_path, tmp_path):
    async def run():
        unrelated = env(tmp_path, name="external-owner")
        try:
            await unrelated.start(tmp_path / "logs")
            client = Env(EnvConfig(id="env_startup_fixture", address=unrelated.env_client.address, startup_timeout=5))
            await client.start(tmp_path / "external")
            broken = env(tmp_path, "slow_ignore_term", workers=4, timeout=30)
            began = time.monotonic()
            with pytest.raises(RuntimeError, match="startup exceeded"):
                await broken.start(tmp_path / "logs")
            assert time.monotonic() - began < 60
            assert len(list((tmp_path / "slow_ignore_term").iterdir())) == 4
            assert_gone(tmp_path / "slow_ignore_term")
            assert broken._env_server_process is None and broken._owned is None
            await client.close()
            assert unrelated._env_server_process.is_alive()
            assert (await unrelated.env_client.info()).num_tasks == 3
        finally:
            await unrelated.close()
        assert_gone(tmp_path / "external-owner")

    asyncio.run(run())


def test_repeated_cancellation_waits_for_all_owned_pool_workers(fixture_path, tmp_path):
    async def run():
        owned = [env(tmp_path, "healthy_ignore_term", workers=3, name=name) for name in ("first", "second")]
        collection = Envs(owned)
        await collection.start(tmp_path / "logs")
        for item in owned:
            deadline = time.monotonic() + 15
            while len(list((tmp_path / item.name).iterdir())) != 3:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.1)
        task = asyncio.create_task(collection.close())
        began = time.monotonic()
        for _ in range(5):
            await asyncio.sleep(0.1)
            task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert time.monotonic() - began < 27
        for item in owned:
            assert item._env_server_process is None and item._owned is None
            assert_gone(tmp_path / item.name)

    asyncio.run(run())


def test_synchronous_shutdown_reaps_orphaned_workers_by_marker(fixture_path, tmp_path):
    async def run():
        owned = [env(tmp_path, "healthy_ignore_term", workers=3, name=name) for name in ("first", "second")]
        collection = Envs(owned)
        owners = []
        try:
            await collection.start(tmp_path / "logs")
            for item in owned:
                deadline = time.monotonic() + 15
                while len(list((tmp_path / item.name).iterdir())) != 3:
                    assert time.monotonic() < deadline
                    await asyncio.sleep(0.1)
                owner = item._owned
                owners.append((owner, tmp_path / item.name))
                assert not {int(record.name) for record in (tmp_path / item.name).iterdir()} & owner.known.keys()
                process = item._env_server_process
                process.kill()
                await asyncio.to_thread(process.join, 5)
                assert not process.is_alive()
            began = time.monotonic()
            await asyncio.to_thread(collection.shutdown)
            assert time.monotonic() - began < 32
            for item in owned:
                assert item._env_server_process is None and item._owned is None
                assert_gone(tmp_path / item.name)
        finally:
            await collection.close()
            for owner, directory in owners:
                owner.known.update(
                    {
                        int(record.name): int(json.loads(record.read_text())["start_ticks"])
                        for record in directory.iterdir()
                    }
                )
                await asyncio.to_thread(owner.terminate, 0)

    asyncio.run(run())


def test_ownership_read_failure_still_notifies_and_stops_direct_child(fixture_path, tmp_path, monkeypatch):
    async def run():
        owned = env(tmp_path)
        await owned.start(tmp_path / "logs")
        process = owned._env_server_process
        original = owned._owned.refresh

        def fail():
            raise OSError("injected ownership read failure")

        try:
            monkeypatch.setattr(owned._owned, "refresh", fail)
            with pytest.raises(OSError, match="ownership read failure"):
                owned._begin_shutdown()
            assert owned._death_pipe is None
            await asyncio.to_thread(process.join, 5)
            assert not process.is_alive()
        finally:
            monkeypatch.setattr(owned._owned, "refresh", original)
            await owned.close()

    asyncio.run(run())


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_startup_timeout_must_be_finite_positive(timeout):
    with pytest.raises(ValueError):
        EnvConfig(id="env_startup_fixture", startup_timeout=timeout)
