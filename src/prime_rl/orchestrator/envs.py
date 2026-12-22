"""Env wrappers over a v1 env server.

Each ``Env`` owns a v1 ``EnvServer`` (spawned as a child process, or an
external one given by ``config.address``) and an ``EnvClient`` to drive it. The
orchestrator never *runs* an environment: it asks the server for ``info``
(``num_tasks`` + whether group scoring is needed), then runs rollouts purely by
**task index**. The server returns a ``Trace`` (a plain ``model_dump`` — derived values are
properties, not serialized) which we validate into a ``Trace[WireTaskData]`` — a real ``vf.Trace``
(never a loose dict) whose task keeps the env's
task-specific fields as extras (``WireTaskData`` allows them). The orchestrator never imports the
env package: the env's *type* and *runtime* both live only in the server, and the orchestrator
drives it purely by task index. (Nothing here reads typed env task fields — only ``task.idx``
and a full ``task.model_dump``, both of which ``WireTaskData`` preserves.)
"""

from __future__ import annotations

import asyncio
import atexit
import multiprocessing as mp
import os
import queue
import signal
import sys
import time
import uuid
from collections.abc import Iterator, Sequence
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Generic, TypeVar

import verifiers.v1 as vf
from verifiers.v1.serve import EnvClient

from prime_rl.configs.orchestrator import EnvConfig, EvalEnvConfig, TrainEnvConfig
from prime_rl.orchestrator.algo import Algorithm, build_algorithm
from prime_rl.orchestrator.sampler import Sampler
from prime_rl.orchestrator.types import Rollout
from prime_rl.utils.diagnostic_supervision import OwnedProcesses
from prime_rl.utils.logger import get_logger

# Every wire trace validates into this type. WireTaskData (extra="allow") keeps the env's task
# fields without importing the env package — the orchestrator never reads them typed (only
# task.idx + task.model_dump).
ROLLOUT_TYPE = Rollout[vf.WireTaskData]
ENV_OWNER_MARKER = "PRIME_RL_ENV_OWNER_ID"


async def _finish_cleanup(awaitable):
    """Repeated cancellation must wait for cleanup before propagating."""
    task = asyncio.ensure_future(awaitable)
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as error:
            cancelled = error
    result = task.result()
    if cancelled is not None:
        raise cancelled
    return result


def _run_env_server(
    *,
    log_file: str,
    log_level: str,
    json_logging: bool,
    ownership_id: str,
    legacy: bool = False,
    **kwargs,
) -> None:
    """Spawned-process entry point: redirect this process's output to ``log_file`` (the
    server's logging + any subprocess-runtime output), then serve via ``serve_env``. The
    worker-pool sizing arrives in ``kwargs`` (``max_workers`` / ``multiplex`` / ``elastic``
    from the env's ``pool``). ``serve_env`` applies ``log_setup`` here and in every spawned
    worker; a worker inherits this process's redirected stdout/stderr, so its per-rollout
    logs reach ``log_file`` too. Top-level so it stays picklable for the ``spawn`` start
    method. ``legacy`` picks the v0 bridge."""
    from functools import partial

    os.environ[ENV_OWNER_MARKER] = ownership_id
    fh = open(log_file, "w", buffering=1)
    os.dup2(fh.fileno(), sys.stdout.fileno())
    os.dup2(fh.fileno(), sys.stderr.fileno())
    from verifiers.v1.serve import serve_env

    from prime_rl.orchestrator.utils import setup_env_server_logging

    serve_env(
        legacy=legacy,
        log_setup=partial(setup_env_server_logging, log_level, json_logging),
        **kwargs,
    )


class Env:
    """Wraps a v1 env server + client. The orchestrator never loads the env."""

    def __init__(self, config: EnvConfig):
        self.config = config
        self.sampling_args: dict = {}
        self.num_tasks: int | None = 0
        """Task count reported by the server; ``None`` means the taskset is infinite."""
        self.requires_group_scoring: bool = False
        self._env_client: EnvClient | None = None
        self._env_server_process: BaseProcess | None = None
        self._death_pipe = None
        self._log_file: Path | None = None
        self._owned: OwnedProcesses | None = None

    @property
    def name(self) -> str:
        return self.config.resolved_name

    @property
    def env_client(self) -> EnvClient:
        if self._env_client is None:
            raise RuntimeError(f"Env {self.name} not started — call start() first.")
        return self._env_client

    async def start(self, log_dir: Path, log_level: str | None = None, json_logging: bool = False) -> None:
        """Spawn the env server (if needed), connect, and cache its ``info``."""
        if self._env_client is not None or self._env_server_process is not None:
            raise RuntimeError(f"Env {self.name} already started")
        deadline = time.monotonic() + self.config.startup_timeout
        try:
            address = self.config.address or await self._spawn(log_dir, log_level or "INFO", json_logging, deadline)
            get_logger().debug(f"Connecting {self.name} to env server {address}")
            self._env_client = EnvClient(address=address)

            async def readiness():
                if self.config.address is not None:
                    await self.env_client.wait_for_server_startup(timeout=self.config.startup_timeout)
                return await self.env_client.info()

            # Pool health is answered by the broker; info must reach an initialized worker.
            task = asyncio.create_task(readiness())
            try:
                while not task.done():
                    self._check_startup(deadline)
                    await asyncio.wait({task}, timeout=min(0.1, max(0, deadline - time.monotonic())))
                info = task.result()
                self._check_startup(None)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            self.num_tasks = info.num_tasks
            self.requires_group_scoring = info.requires_group_scoring
        except BaseException:
            await self.close()
            raise
        num_tasks = self.num_tasks if self.num_tasks is not None else "infinite"
        get_logger().info(f"Env {self.name} ready: num_tasks={num_tasks} group_scoring={self.requires_group_scoring}")

    def _check_startup(self, deadline: float | None, phase: str = "waiting for an initialized worker") -> None:
        process = self._env_server_process
        reason = None
        if process is not None and process.exitcode is not None:
            reason = f"server exited with code {process.exitcode}"
        elif deadline is not None and time.monotonic() >= deadline:
            reason = f"startup exceeded {self.config.startup_timeout}s {phase}"
        if reason is not None:
            tail = ""
            if self._log_file is not None and self._log_file.exists():
                with self._log_file.open("rb") as stream:
                    stream.seek(max(0, self._log_file.stat().st_size - 4096))
                    tail = stream.read().decode(errors="replace")
            location = f"log={self._log_file}" if self._log_file is not None else f"address={self.config.address}"
            raise RuntimeError(f"Env {self.name}: {reason}; {location}\n{tail}")

    async def _spawn(self, log_dir: Path, log_level: str, json_logging: bool, deadline: float) -> str:
        """Spawn a v1 EnvServer child process (it loads the env; we never do).
        The server binds an OS-assigned port (``:0``) and reports the concrete
        address back over a queue — no free-port guess, no TOCTOU race. Its output
        goes to ``<log_dir>/<name>.log`` (``log_dir`` is already the train/eval-split
        ``.../logs/envs/{train,eval}`` the orchestrator passes in)."""
        ctx = mp.get_context("spawn")
        if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
            raise RuntimeError("Owned environment cleanup requires Linux pidfd support in this Python runtime")
        ownership_id = uuid.uuid4().hex
        address_queue: mp.Queue = ctx.Queue()
        log_file = log_dir / f"{self.name}.log"
        self._log_file = log_file
        log_file.parent.mkdir(parents=True, exist_ok=True)
        get_logger().debug(f"Spawning env server {self.name} (id={self.config.env_id}, log={log_file})")
        server_kwargs = (
            dict(
                legacy=True,
                env_id=self.config.env_id,
                env_args=self.config.args,
                extra_env_kwargs=self.config.extra_env_kwargs,
            )
            if self.config.is_legacy
            else dict(legacy=False, config=self.config)
        )
        parent_pipe, child_pipe = ctx.Pipe()
        self._death_pipe = parent_pipe
        process = ctx.Process(
            target=_run_env_server,
            kwargs=dict(
                log_file=str(log_file),
                log_level=log_level,
                json_logging=json_logging,
                ownership_id=ownership_id,
                **vf.pool_serve_kwargs(self.config.pool),
                address="tcp://127.0.0.1:0",
                address_queue=address_queue,
                death_pipe=child_pipe,
                **server_kwargs,
            ),
            daemon=False,
        )
        try:
            self._owned = OwnedProcesses(None, ownership_id, marker_name=ENV_OWNER_MARKER)
            process.start()
            self._env_server_process = process
            self._owned.root_pid = process.pid
            self._owned.refresh()
            child_pipe.close()
            while True:
                self._check_startup(deadline, "waiting for the server address")
                try:
                    address = address_queue.get_nowait()
                    break
                except queue.Empty:
                    await asyncio.sleep(min(0.1, max(0, deadline - time.monotonic())))
        finally:
            child_pipe.close()
            address_queue.close()
            address_queue.join_thread()
        get_logger().debug(f"Env server {self.name} bound at {address}")
        return address

    def _sampling(self, cache_salt: str | None) -> vf.SamplingConfig:
        sampling = {**self.sampling_args}
        if cache_salt is not None:
            sampling["extra_body"] = {**sampling.get("extra_body", {}), "cache_salt": cache_salt}
        return vf.SamplingConfig(**sampling)

    async def run_rollout(
        self, client: vf.ClientConfig, task_idx: int, model_name: str, cache_salt: str | None
    ) -> Rollout:
        """Run a single rollout for ``task_idx``; return a typed Trace."""
        wire = await self.env_client.run_rollout(
            task_idx=task_idx,
            client=client,
            model=model_name,
            sampling=self._sampling(cache_salt),
        )
        return ROLLOUT_TYPE.model_construct(**dict(wire))

    async def run_group(
        self, client: vf.ClientConfig, task_idx: int, model_name: str, group_size: int, cache_salt: str | None
    ) -> list[Rollout]:
        """Run a group of rollouts for ``task_idx`` (group-scoring envs); return typed Traces."""
        wires = await self.env_client.run_group(
            task_idx=task_idx,
            n=group_size,
            client=client,
            model=model_name,
            sampling=self._sampling(cache_salt),
        )
        return [ROLLOUT_TYPE.model_construct(**dict(wire)) for wire in wires]

    def _begin_shutdown(self) -> None:
        try:
            if self._owned is not None:
                self._owned.refresh()
        finally:
            try:
                if self._death_pipe is not None:
                    self._death_pipe.close()
                    self._death_pipe = None
            finally:
                process = self._env_server_process
                if process is not None and process.is_alive():
                    process.terminate()

    def shutdown(self, deadline: float | None = None) -> None:
        deadline = time.monotonic() + 20 if deadline is None else deadline
        self._begin_shutdown()
        process = self._env_server_process
        if process is not None:
            if self._owned is None:
                raise RuntimeError(f"Env {self.name}: missing ownership record for server {process.pid}")
            now = time.monotonic()
            self._owned.terminate(timeout=max(0, deadline - now))
            process.join(timeout=5)
            if process.is_alive():
                raise RuntimeError(f"Env {self.name}: server {process.pid} survived cleanup")
            self._env_server_process = None
            self._owned = None

    async def close(self) -> None:
        """Close our client and reap our server; external servers remain untouched."""

        async def cleanup():
            client, self._env_client = self._env_client, None
            actions = [asyncio.to_thread(self.shutdown)]
            if client is not None:
                actions.append(client.close())
            results = await asyncio.gather(*actions, return_exceptions=True)
            failures = [result for result in results if isinstance(result, BaseException)]
            if failures:
                raise BaseExceptionGroup(f"Env {self.name} cleanup failed", failures)

        await _finish_cleanup(cleanup())


class TrainEnv(Env):
    config: TrainEnvConfig

    def __init__(self, config: TrainEnvConfig, sampler: Sampler, algorithm: Algorithm):
        super().__init__(config)
        self.sampler = sampler
        self.algorithm = algorithm
        self.sampling_args = sampler.sampling_args(config.sampling.to_sampling_args())


class EvalEnv(Env):
    config: EvalEnvConfig

    def __init__(self, config: EvalEnvConfig):
        super().__init__(config)
        self.sampling_args = config.sampling.to_sampling_args()
        self.examples: list[dict] = []

    async def start(self, log_dir: Path, log_level: str | None = None, json_logging: bool = False) -> None:
        await super().start(log_dir=log_dir, log_level=log_level, json_logging=json_logging)
        if self.num_tasks is None:
            if self.config.num_examples < 0:
                raise ValueError(f"Eval env {self.name} has an infinite taskset — set num_examples to bound it")
            n = self.config.num_examples
        else:
            n = self.num_tasks if self.config.num_examples < 0 else min(self.config.num_examples, self.num_tasks)
        self.examples = [{"task_idx": i} for i in range(n)]


EnvT = TypeVar("EnvT", bound=Env)


class Envs(Generic[EnvT]):
    """Base container for a set of Env instances."""

    _envs: dict[str, EnvT]

    def __init__(self, envs: Sequence[EnvT]):
        self._envs = {env.name: env for env in envs}
        if len(self._envs) != len(envs):
            raise ValueError("Environment names must be unique within a group")

    @property
    def names(self) -> list[str]:
        return list(self._envs.keys())

    @property
    def configs(self) -> list[EnvConfig]:
        return [env.config for env in self._envs.values()]

    def get(self, name: str) -> EnvT:
        return self._envs[name]

    def __iter__(self) -> Iterator[EnvT]:
        return iter(self._envs.values())

    def __len__(self) -> int:
        return len(self._envs)

    async def start(self, log_dir: Path, log_level: str | None = None, json_logging: bool = False) -> None:
        """Spawn env servers (where needed) and connect, one at a time. Each server
        binds an OS-assigned port and reports it back, so there's no port race."""
        atexit.register(self.shutdown)
        try:
            for env in self:
                await env.start(log_dir=log_dir, log_level=log_level, json_logging=json_logging)
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        """Close every client/server, including after partially successful startup."""

        async def cleanup():
            results = await asyncio.gather(*(env.close() for env in self), return_exceptions=True)
            failures = [result for result in results if isinstance(result, BaseException)]
            if failures:
                raise BaseExceptionGroup("Environment cleanup failed", failures)
            atexit.unregister(self.shutdown)

        await _finish_cleanup(cleanup())

    def shutdown(self) -> None:
        """Terminate all spawned env server processes."""
        failures = []
        deadline = time.monotonic() + 20
        for env in self:
            try:
                env._begin_shutdown()
            except Exception as error:
                failures.append(error)
        for env in self:
            try:
                env.shutdown(deadline=deadline)
            except Exception as error:
                failures.append(error)
        if failures:
            raise ExceptionGroup("Environment shutdown failed", failures)


class TrainEnvs(Envs[TrainEnv]):
    """Collection of training environments, each paired with its rollout
    :class:`Sampler` and runtime :class:`Algorithm`, built from the env's
    resolved algorithm config."""

    def __init__(self, configs: Sequence[TrainEnvConfig], *, policy_pool, renderer_config=None):
        self._envs: dict[str, TrainEnv] = {}
        for config in configs:
            assert config.algo is not None, "TrainEnvConfig.algo must be resolved before env construction"
            env = TrainEnv(
                config,
                Sampler(config.algo.sampling, policy_pool, renderer_config),
                build_algorithm(config.algo, policy_pool),
            )
            self._envs[env.name] = env


class EvalEnvs(Envs[EvalEnv]):
    """Collection of evaluation environments."""

    def __init__(self, configs: Sequence[EvalEnvConfig]):
        self._envs: dict[str, EvalEnv] = {}
        for config in configs:
            env = EvalEnv(config)
            self._envs[env.name] = env
