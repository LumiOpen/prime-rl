"""CPU component providers for a real prepared-supervisor failure/seal test.

The policy is readiness-only, the environment is finite synthetic TrainSource,
and the trainer uses real fixed-roster gloo/DCP through the checkpoint helper.
No native GPU trainer/provider/collective execution is claimed.
"""

import asyncio
import json
import os
import signal
import socket
import sys
import time
import tomllib
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace as NS
from urllib.parse import urlsplit

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.orchestrator.ckpt import CheckpointManager
from prime_rl.orchestrator.train_source import TrainSource
from prime_rl.orchestrator.types import Progress
from prime_rl.utils import checkpoint_recovery as recovery
from prime_rl.utils import rl_observation as observation
from prime_rl.utils.component_services import policy_services
from prime_rl.utils.run_prepared_components import commands as production_commands


def cpu_commands(directory, plan, task, python, endpoint, observation_id):
    from prime_rl.utils.component_services import selected_devices

    script = Path(__file__).resolve()
    if plan.get("layout") == "single_node":
        original = production_commands(directory, plan, task, python, endpoint, observation_id)
        names = selected_devices(plan, task, list(range(plan["gpus_per_node"])))
        assert set(original) == set(names)
        result = {}
        for name, argv in original.items():
            if name == "trainer":
                boundary = argv.index("prime_rl.trainer.rl.train") - 1
                assert argv[boundary] == "-m"
                assert f"--nproc-per-node={plan['trainer_world_size']}" in argv
                result[name] = [*argv[:boundary], str(script), str(directory), name]
            else:
                assert argv[:2] == [python, "-m"]
                result[name] = [python, str(script), str(directory), name]
        return result
    if task == 0:
        return {
            "trainer": [
                python,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={plan['trainer_world_size']}",
                str(script),
                str(directory),
                "trainer",
            ]
        }
    names = selected_devices(plan, task, list(range(plan["gpus_per_node"])))
    return {name: [python, str(script), str(directory), name] for name in names}


def main():
    directory, role = Path(sys.argv[1]), sys.argv[2]
    socket.gethostname = lambda: os.environ["SLURMD_NODENAME"]
    report = json.loads((directory / "run-completion.json").read_text())
    from prime_rl.utils import run_prepared_components

    run_prepared_components.commands = cpu_commands
    if role == "trainer":
        from tests.unit import checkpoint_recovery_cpu

        stage = "save" if report["configured"]["recovery"]["restore"] is None else "load"
        sys.argv = [sys.argv[0], str(directory), stage]
        checkpoint_recovery_cpu.main()
        deadline = time.monotonic() + 30
        count = report["plan"]["trainer_world_size"]
        while (
            not (directory / "orchestrator-checkpoint-ready").exists()
            or len(list(directory.glob(stage + "-process*.json"))) != count
        ):
            if time.monotonic() >= deadline:
                raise TimeoutError("CPU orchestrator did not save")
            time.sleep(0.02)
        if stage == "save" and os.environ.get("PRIME_CPU_CLEANUP_CASE"):
            while True:
                time.sleep(0.1)
        raise SystemExit(23)
    if role == "orchestrator":
        config = OrchestratorConfig.model_validate(tomllib.loads((directory / "orchestrator.toml").read_text()))
        configured = recovery.context(config, "orchestrator")

        async def info():
            return NS(model_dump=lambda **kwargs: {"num_tasks": 13})

        envs = [
            NS(
                name=env.resolved_name,
                num_tasks=13,
                requires_group_scoring=False,
                config=NS(group_size=4, ratio=1),
                env_client=NS(info=info),
            )
            for env in config.train.env
        ]
        env_info = asyncio.run(recovery.environment_info(configured, envs))
        source = TrainSource(envs, seed=config.seed)
        manager = CheckpointManager(config.output_dir, config.ckpt)
        if configured["document"]["restore"] is None:
            manager.save(
                Progress(step=config.ckpt.interval + 1),
                config.ckpt.interval,
                source.state_dict(),
                recovery=configured,
                env_info=env_info,
            )
        else:
            progress = Progress()
            path = configured["document"]["restore"]["orchestrator"]["artifact"]["pin"]["path"]
            state = manager.load_from_path(progress, Path(path))
            recovery.orchestrator_restored(configured, source, state, progress)
            observation.emit("batch_sent", step=config.ckpt.interval + 1)
        (directory / "orchestrator-checkpoint-ready").touch()
        while True:
            time.sleep(0.1)
    engine = str(uuid.uuid4())
    slow_role = "inference-0" if os.environ.get("PRIME_CPU_CLEANUP_CASE") == "peer" else "judge"
    if os.environ.get("PRIME_CPU_CLEANUP_CASE") and role == slow_role:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if role != "judge":
        observation.emit("request_consistency_initialized", _durable=True, engine_id=engine)
    (directory / f"cpu-service-{role}.json").write_text(json.dumps({"pid": os.getpid(), "engine": engine}))

    class Status(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            value = (
                {"data": [{"id": report["plan"]["judge"]["model"]}]}
                if role == "judge"
                else {"mode": "request_drain", "state": "open", "engine_id": engine, "transport": "nccl"}
            )
            self.wfile.write(json.dumps(value).encode())

        def log_message(self, *args):
            pass

    endpoint = (
        report["plan"]["judge"]["endpoint"]
        if role == "judge"
        else next(policy["endpoint"] for policy in policy_services(report["plan"]) if policy["name"] == role)
    )
    HTTPServer(("0.0.0.0", urlsplit(endpoint).port), Status).serve_forever()


if __name__ == "__main__":
    main()
