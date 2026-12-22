import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import tomli_w

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.utils.diagnostic_supervision import OwnedProcesses, Stop
from prime_rl.utils.preflight_envs import preflight


def run_preflight(
    tmp_path, *, modes=("healthy",), exclusions=None, finite=False, evaluation=False, workers=1, timeout=30
):
    fixture = Path(__file__).parents[1] / "fixtures"
    groups = []
    for index, mode in enumerate(modes):
        pids = tmp_path / f"pids-{index}"
        pids.mkdir()
        groups.append(
            {
                "id": "env_startup_fixture",
                "name": f"custom-{index}",
                "startup_timeout": timeout,
                "pool": {"type": "static", "num_workers": workers},
                "args": {
                    "mode": "${MODE}" if index == 0 else mode,
                    "pid_directory": str(pids),
                    "tasks": 0 if mode == "empty" else 3,
                },
            }
        )
    (tmp_path / "exclusions.json").write_text(json.dumps(exclusions or {}))
    document = {"train": {"env": groups}, "exclude_tasks_path": "${EXCLUSIONS}"}
    if evaluation:
        pids = tmp_path / "pids-eval"
        pids.mkdir()
        document["eval"] = {
            "env": [
                {
                    "id": "env_startup_fixture",
                    "name": "heldout",
                    "num_examples": 2,
                    "pool": {"type": "static", "num_workers": 1},
                    "args": {"pid_directory": str(pids)},
                }
            ]
        }
    config = tmp_path / "orchestrator.toml"
    config.write_text(tomli_w.dumps(document))
    bindings = tmp_path / "bindings.json"
    bindings.write_text(json.dumps({"MODE": modes[0], "EXCLUSIONS": str(tmp_path / "exclusions.json")}))
    output = tmp_path / "result"
    original = config.read_bytes()
    command = [
        sys.executable,
        "-B",
        "-m",
        "prime_rl.utils.preflight_envs",
        "--orchestrator",
        str(config),
        "--bindings",
        str(bindings),
        "--output",
        str(output),
    ]
    if finite:
        command.append("--require-finite")
    result = subprocess.run(
        command,
        env={**os.environ, "PYTHONPATH": str(fixture) + os.pathsep + os.environ.get("PYTHONPATH", "")},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (output / "result.json").exists(), result.stderr
    report = json.loads((output / "result.json").read_text())
    assert config.read_bytes() == original
    for directory in tmp_path.glob("pids-*"):
        for record in directory.iterdir():
            try:
                fields = Path(f"/proc/{record.name}/stat").read_text().rsplit(") ", 1)[1].split()
            except FileNotFoundError:
                continue
            assert fields[0] == "Z" or fields[19] != json.loads(record.read_text())["start_ticks"]
    return result, report, output


def test_cli_authored_roster_bindings_exclusions_and_eval(tmp_path):
    result, report, output = run_preflight(
        tmp_path,
        modes=("healthy", "healthy"),
        exclusions={"custom-0": [0, 1, 2], "custom-1": [1], "unused": [0]},
        evaluation=True,
    )
    assert result.returncode == 0, result.stderr
    assert report["status"] == "passed" and report["cleanup_completed"] is True
    first, second, evaluation = report["environments"]
    assert first["full_pool_fallback"] is True and first["first_epoch_tasks"] == 3
    assert second["full_pool_fallback"] is False and second["first_epoch_tasks"] == 2
    assert evaluation["selected_examples"] == 2
    assert report["unused_exclusion_names"] == ["unused"]
    assert json.loads((output / "inputs.json").read_text())["bound_names"] == ["EXCLUSIONS", "MODE"]


def test_cli_partial_failure_is_nonzero_with_cleanup_receipt(tmp_path):
    result, report, _ = run_preflight(tmp_path, modes=("healthy", "load_failure"))
    assert result.returncode != 0 and report["status"] == "failed"
    assert report["cleanup_completed"] is True
    assert "initialization failure" in report["failure"]


def test_cli_cleanup_receipt_covers_four_sigterm_ignoring_workers(tmp_path):
    result, report, _ = run_preflight(tmp_path, modes=("slow_ignore_term",), workers=4, timeout=30)
    assert result.returncode != 0 and report["status"] == "failed"
    assert report["cleanup_completed"] is True
    assert "startup exceeded" in report["failure"]
    assert len(list((tmp_path / "pids-0").iterdir())) == 4


@pytest.mark.parametrize("finite", [False, True])
def test_infinite_wire_count_is_supported_or_explicitly_refused(tmp_path, finite):
    result, report, _ = run_preflight(
        tmp_path, modes=("infinite_info",), exclusions={"custom-0": [3, 5]}, finite=finite
    )
    assert report["cleanup_completed"] is True
    if finite:
        assert result.returncode != 0 and "infinite taskset" in report["failure"]
    else:
        assert result.returncode == 0, result.stderr
        row = report["environments"][0]
        assert row["num_tasks"] is None and row["first_epoch_tasks"] is None and row["initial_cursor"] == 6


def test_empty_training_dataset_fails(tmp_path):
    result, report, _ = run_preflight(tmp_path, modes=("empty",))
    assert result.returncode != 0
    assert report["cleanup_completed"] and "has no tasks" in report["failure"]


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_cancelled_preflight_retains_cleanup_outcome(tmp_path, monkeypatch, cleanup_fails):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "fixtures"))
    pid_directory = tmp_path / "pids"
    pid_directory.mkdir()
    output = tmp_path / "result"
    output.mkdir()
    config = OrchestratorConfig.model_validate(
        {
            "train": {
                "env": [
                    {
                        "id": "env_startup_fixture",
                        "pool": {"type": "static", "num_workers": 1},
                        "args": {"pid_directory": str(pid_directory)},
                    }
                ]
            }
        }
    )
    cleaning = threading.Event()
    original = OwnedProcesses.terminate

    def delayed(self, timeout=20):
        result = original(self, timeout=timeout)
        cleaning.set()
        time.sleep(0.5)
        if cleanup_fails:
            raise Stop("injected cleanup failure after child exit")
        return result

    monkeypatch.setattr(OwnedProcesses, "terminate", delayed)

    async def run():
        task = asyncio.create_task(preflight(config, output))
        deadline = time.monotonic() + 30
        while not cleaning.is_set():
            assert time.monotonic() < deadline and not task.done()
            await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(BaseExceptionGroup if cleanup_fails else asyncio.CancelledError):
            await task

    asyncio.run(run())
    report = json.loads((output / "result.json").read_text())
    assert report["status"] == "failed"
    assert report["cleanup_completed"] is not cleanup_fails
    if cleanup_fails:
        assert "injected cleanup failure after child exit" in str(report["cleanup_errors"])
    else:
        assert "cleanup_errors" not in report
        assert "CancelledError" in report["cleanup_interruption"]
