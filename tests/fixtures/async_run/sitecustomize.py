"""Explicit CPU-only model-work substitutions for the native CLI sandbox."""

import os
from pathlib import Path

if os.environ.get("ASYNC_CPU_FIXTURE") == "1":
    from prime_rl.utils import async_checkpoint_lifecycle as lifecycle
    from prime_rl.utils import async_run_inputs as inputs
    from prime_rl.utils.checkpoint_observation import pin

    original_launch = lifecycle.launch_args
    original_version = lifecycle.package_version

    def fixture_version(name):
        return original_version(name) or "unavailable-in-cpu-fixture"

    def fixture_templates(config, parent, identity):
        return [
            {
                "environment": spec.name,
                "rows": 1,
                "sample_index": 0,
                "prompt_tokens": 3,
                "template_equal": False,
                "simulated": True,
                "module": __file__,
                "module_pin": pin(Path(__file__)),
            }
            for spec in config.train.env
        ]

    def fixture_launch(*arguments):
        if "prime_rl.entrypoints.trainer" in arguments:
            return original_launch(
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node",
                "4",
                "--module",
                "async_fixture_backend",
                "trainer",
                arguments[-1],
            )
        if "prime_rl.entrypoints.inference" in arguments:
            return original_launch("-m", "async_fixture_backend", "policy", arguments[-1])
        if "prime_rl.entrypoints.orchestrator" in arguments:
            return original_launch("-m", "async_fixture_backend", "orchestrator", arguments[-1])
        return original_launch(*arguments)

    lifecycle.package_version = fixture_version
    lifecycle.launch_args = fixture_launch
    inputs.template_checks = fixture_templates
