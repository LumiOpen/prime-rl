"""Create a private CPU sandbox for the real native async_run commands."""

import argparse
import importlib.util
import json
import shlex
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from prime_rl.utils.checkpoint_observation import pin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.absolute()
    if output.exists():
        parser.error("Use a new sandbox directory")
    native = Path(__file__).resolve().parents[3]
    revision = subprocess.check_output(["git", "-C", str(native), "rev-parse", "HEAD"], text=True).strip()
    runtime, recipe = output / "runtime", output / "recipe"
    runtime.mkdir(parents=True)
    recipe.mkdir()
    for name in ("sitecustomize.py", "async_fixture_backend.py"):
        shutil.copyfile(Path(__file__).parent / name, runtime / name)
    for name in ("orjson", "beartype", "jaxtyping"):
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.submodule_search_locations:
            parser.error(f"CPU test runtime needs {name}")
        shutil.copytree(
            next(iter(spec.submodule_search_locations)),
            runtime / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for name in ("trainer.toml", "orchestrator.toml", "inference.toml"):
        shutil.copyfile(native / "tests/unit/utils/fixtures/stock_async" / name, recipe / name)
    paths = {"POLICY_MODEL": output / "model", "DATA_MATH_EN": output / "english", "DATA_MATH_FI": output / "finnish"}
    for name, path in paths.items():
        path.mkdir()
        (path / ("model.safetensors" if name == "POLICY_MODEL" else "train.jsonl")).write_text(
            '{"simulation":true,"problem":"1+1","translated_problem":"1+1","answer":"2"}\n'
        )
        for file in path.iterdir():
            file.chmod(0o444)
        path.chmod(0o555)
    parent = {
        "schema_version": 1,
        "kind": "released_checkpoint",
        "repository": "cpu-fixture/simulated",
        "revision": "simulated-model-work",
        "files": {file.name: pin(file) for file in paths["POLICY_MODEL"].iterdir()},
        "eos_token_id": 4,
        "think_end_token_id": 17,
    }
    (recipe / "parent.json").write_text(json.dumps(parent, indent=2) + "\n")
    recipe_value = {
        "schema": "prime-rl-stock-async-recipe-v1",
        "name": "cpu-cli-fixture",
        "source_base": "499fb3ddf18a64432724b13cfafdc3db3f83d589",
        "native_revision": revision,
        "trainer": "trainer.toml",
        "orchestrator": "orchestrator.toml",
        "inference": "inference.toml",
        "parent": "parent.json",
        "qualification": False,
    }
    (recipe / "recipe.json").write_text(json.dumps(recipe_value, indent=2) + "\n")
    sockets = []
    for _ in range(10):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sockets.append(sock)
    ports = [sock.getsockname()[1] for sock in sockets]
    for sock in sockets:
        sock.close()
    runtime_files = []
    for path in sorted(runtime.rglob("*"), reverse=True):
        if path.is_file():
            path.chmod(0o444)
            runtime_files.append(str(path))
        elif path.is_dir():
            path.chmod(0o555)
    runtime.chmod(0o555)
    bindings = {
        "schema": "prime-rl-stock-async-bindings-v1",
        "paths": {key: str(value) for key, value in paths.items()},
        "runtime": {"python": sys.executable, "pythonpath": [str(runtime)], "files": runtime_files},
        "execution": {
            "site": "CPU-FIXTURE-NO-GPU-QUALIFICATION",
            "backend": "rocm",
            "visible_devices": list(map(str, range(6))),
            "devices": {"trainer": [0, 1, 2, 3], "policy-0": [4], "policy-1": [5]},
            "ports": {"policy": ports[:2], "rpc": ports[2:4], "broadcast": ports[4]},
            "environment": {"ASYNC_CPU_FIXTURE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            "timeout_seconds": 120,
            "observation_timeout_seconds": 30,
        },
    }
    (output / "bindings.json").write_text(json.dumps(bindings, indent=2) + "\n")
    bindings["execution"]["environment"]["ASYNC_CPU_FIXTURE_FAIL_TRAINER"] = "1"
    bindings["execution"]["ports"] = {"policy": ports[5:7], "rpc": ports[7:9], "broadcast": ports[9]}
    (output / "bindings-fail.json").write_text(json.dumps(bindings, indent=2) + "\n")
    uv = shutil.which("uv")
    assert uv is not None
    pythonpath = (
        ":".join(
            str(native / name)
            for name in (
                "src",
                "packages/prime-rl-configs/src",
                "deps/pydantic-config/src",
                "deps/renderers",
                "deps/verifiers",
            )
        )
        + ":"
        + str(runtime)
    )
    command = [
        uv,
        "run",
        "--no-project",
        "--offline",
        "--python",
        sys.executable,
        sys.executable,
        "-B",
        "-m",
        "prime_rl.utils.async_run",
    ]
    (output / "fixture-cli").write_text(
        "#!/bin/sh\n# CPU fixture only: all model work is simulated.\nexport ASYNC_CPU_FIXTURE=1 PYTHONDONTWRITEBYTECODE=1\nexport ROCR_VISIBLE_DEVICES=0,1,2,3,4,5\nunset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL\nexport PYTHONPATH="
        + shlex.quote(pythonpath)
        + "\nexec "
        + shlex.join(command)
        + ' "$@"\n'
    )
    (output / "fixture-cli").chmod(0o755)
    print(
        json.dumps(
            {
                "sandbox": str(output),
                "cli": str(output / "fixture-cli"),
                "recipe": str(recipe),
                "bindings": str(output / "bindings.json"),
                "scope": "SIMULATED model/template work; real source/config/process/DCP/observer checks; no GPU qualification",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
