"""CPU component providers for a real prepared-supervisor failure/seal test.

The policy is readiness-only, the environment is finite synthetic TrainSource,
and the trainer uses real single-rank gloo/DCP through the checkpoint helper.
No native GPU trainer/provider/collective execution is claimed.
"""

import json
import os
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


def main():
    directory, role = Path(sys.argv[1]), sys.argv[2]
    socket.gethostname = lambda: os.environ["SLURMD_NODENAME"]
    report = json.loads((directory / "run-completion.json").read_text())
    if role == "trainer":
        from tests.unit import checkpoint_recovery_cpu

        sys.argv = [sys.argv[0], str(directory), "save"]
        checkpoint_recovery_cpu.main()
        deadline = time.monotonic() + 15
        while not (directory / "orchestrator-checkpoint-ready").exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("CPU orchestrator did not save")
            time.sleep(0.02)
        raise SystemExit(23)
    if role == "orchestrator":
        config = OrchestratorConfig.model_validate(tomllib.loads((directory / "orchestrator.toml").read_text()))
        configured = recovery.context(config, "orchestrator")
        source = TrainSource(
            [NS(name="toy", num_tasks=13, requires_group_scoring=False, config=NS(group_size=4, ratio=1))],
            seed=config.seed,
        )
        CheckpointManager(config.output_dir, config.ckpt).save(
            Progress(step=3), 2, source.state_dict(), recovery=configured, env_info={"toy": {"num_tasks": 13}}
        )
        (directory / "orchestrator-checkpoint-ready").touch()
        while True:
            time.sleep(0.1)
    engine = str(uuid.uuid4())
    observation.emit("request_consistency_initialized", _durable=True, engine_id=engine)

    class Status(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {"mode": "request_drain", "state": "open", "engine_id": engine, "transport": "nccl"}
                ).encode()
            )

        def log_message(self, *args):
            pass

    HTTPServer(("127.0.0.1", urlsplit(report["plan"]["policy_endpoint"]).port), Status).serve_forever()


if __name__ == "__main__":
    main()
