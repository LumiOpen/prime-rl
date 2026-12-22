"""Synthetic legacy environment loaded by real spawned Verifiers servers."""

import json
import os
import signal
import time
from pathlib import Path


def load_environment(mode="healthy", tasks=3, pid_directory=None):
    if mode in {"slow_ignore_term", "healthy_ignore_term"}:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if pid_directory:
        Path(pid_directory, str(os.getpid())).write_text(
            json.dumps(
                {"mode": mode, "start_ticks": Path("/proc/self/stat").read_text().rsplit(") ", 1)[1].split()[19]}
            )
        )
    if mode == "load_failure":
        raise RuntimeError("deliberate taskset initialization failure")
    if mode in {"slow", "slow_ignore_term"}:
        time.sleep(60)
    if mode == "die_in_info":
        from verifiers.v1.legacy import LegacyEnvServer

        async def die(*args, **kwargs):
            os._exit(23)

        LegacyEnvServer._handle = die
    if mode == "infinite_info":
        from verifiers.v1.legacy import LegacyEnvServer

        original = LegacyEnvServer._handle

        async def infinite(self, *args, **kwargs):
            self.num_tasks = None
            return await original(self, *args, **kwargs)

        LegacyEnvServer._handle = infinite
    from datasets import Dataset
    from verifiers import SingleTurnEnv

    dataset = Dataset.from_dict({"question": ["synthetic prompt"] * tasks, "answer": ["1"] * tasks})
    return SingleTurnEnv(dataset=dataset)
