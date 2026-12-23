"""Explicit CPU-only model-work substitutions for the native CLI sandbox."""

import os
import shutil
import sys
from pathlib import Path

if os.environ.get("ASYNC_CPU_FIXTURE") == "1":
    from prime_rl.utils import async_checkpoint_lifecycle as lifecycle
    from prime_rl.utils import async_checkpoint_resume as resume
    from prime_rl.utils import async_run_inputs as inputs
    from prime_rl.utils.checkpoint_observation import need, pin

    original_launch = lifecycle.launch_args

    def fixture_runtime_check(request):
        runtime = request["runtime"]
        need(runtime.get("simulation") is True, "CPU fixture runtime must declare simulation")
        need(Path(sys.executable).resolve() == Path(runtime["python"]).resolve(), "Wrong CPU fixture Python")
        need(
            all(Path(path).is_dir() and resume.readonly(path) for path in runtime["pythonpath"]),
            "Fixture dependencies must be readonly",
        )
        need(
            {path: pin(Path(path)) for path in runtime["files"]} == runtime["files"],
            "CPU fixture runtime input changed",
        )
        actual = {name: lifecycle.package_version(name) for name in inputs.PACKAGES}
        need(actual == runtime["packages"], "Actual CPU package metadata changed")
        return actual

    def fixture_runtime(bindings):
        declared = bindings["runtime"]
        uv = shutil.which("uv")
        need(uv is not None, "CPU fixture requires uv")
        runtime = {
            "python": declared["python"],
            "pythonpath": declared["pythonpath"],
            "files": {path: pin(Path(path)) for path in declared["files"]},
            "packages": {name: lifecycle.package_version(name) for name in inputs.PACKAGES},
            "python_file": pin(Path(sys.executable).resolve()),
            "uv": {"path": str(Path(uv).resolve()), "pin": pin(Path(uv).resolve())},
            "simulation": True,
            "simulated_framework_boundary": [
                "model and tokenizer",
                "reward environment",
                "policy inference and weight transfer",
                "training shape/algorithm",
            ],
            "actual_execution": "CPU Gloo, tiny AdamW updates, DCP save/load, native observer and process lifecycle",
        }
        fixture_runtime_check({"runtime": runtime})
        return runtime

    def fixture_templates(config, parent, identity):
        return [
            {
                "environment": spec.name,
                "rows": 1,
                "sample_index": 0,
                "prompt_tokens": 3,
                "template_equal": False,
                "simulation": True,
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

    resume.verify_runtime = fixture_runtime_check
    inputs.capture_runtime = fixture_runtime
    lifecycle.launch_args = fixture_launch
    inputs.template_checks = fixture_templates
