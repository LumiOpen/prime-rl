"""Failure finalization contracts; no scheduler or GPU qualification."""

import copy
import json

import pytest

from prime_rl.utils import run_prepared_components as components


@pytest.fixture
def failed_records(tmp_path):
    plan = {
        "nodes": 3,
        "trainer_nodes": 1,
        "gpus_per_node": 4,
        "trainer_world_size": 4,
        "policy_endpoint": "http://127.0.0.2:8000/v1",
        "policies": [
            {
                "task": 1,
                "name": f"inference-{i}",
                "gpu": i,
                "port": 8000 + i,
                "endpoint": f"http://127.0.0.2:{8000 + i}/v1",
            }
            for i in range(2)
        ],
        "judge": {"task": 2, "gpus": 2},
        "tasks": [
            {"task": 0, "role": "trainer", "trainer_ranks": list(range(4))},
            {"task": 1, "role": "coordinator", "trainer_ranks": []},
            {"task": 2, "role": "judge", "trainer_ranks": []},
        ],
    }
    report = {
        "plan": plan,
        "observation_id": "this-observation",
        "source": {"content_sha256": "source"},
        "parent": {"content_sha256": "parent"},
        "prepared": {"handoff": {"sha256": "handoff"}},
        "launch": None,
        "failure": "original failure",
        "task_receipts": None,
        "status": "failed",
    }
    control = tmp_path / "component-execution"
    control.mkdir()
    step = dict(nodes=3, job_id=123, step_id=4, restart_count=0, rdzv_port=29531)
    binding = components.input_binding(report)
    bootstrap = dict(
        binding=binding,
        observation_id=report["observation_id"],
        step=step,
        source=report["source"],
        parent=report["parent"],
    )
    components.write_report(control / "bootstrap.json", bootstrap)
    report["bootstrap"] = components.pin(control / "bootstrap.json")
    launch = dict(
        binding=binding, observation_id=report["observation_id"], step=step, rdzv_endpoint="127.0.0.1:29531", tasks=[]
    )
    for task in range(3):
        directory = control / "tasks" / str(task)
        directory.mkdir(parents=True)
        host = f"127.0.0.{task + 1}"
        preflight = dict(
            binding=binding,
            observation_id=report["observation_id"],
            role=plan["tasks"][task]["role"],
            scheduler={**step, "task": task, "hostname": host, "node_name": host},
            runtime={"python_executable": "/usr/bin/python"},
            source=report["source"],
            parent=report["parent"],
            assigned_devices=list(range(4)),
            selected_devices=components.selected_devices(plan, task, list(range(4))),
        )
        components.write_report(directory / "preflight.json", preflight)
        command = components.commands(
            tmp_path, plan, task, "/usr/bin/python", launch["rdzv_endpoint"], report["observation_id"]
        )
        placement = dict(
            hostname=host,
            **plan["tasks"][task],
            preflight=components.pin(directory / "preflight.json"),
            commands=command,
        )
        launch["tasks"].append(placement)
        lifecycle = dict(
            task=task,
            observation_id=report["observation_id"],
            binding=binding,
            preflight=placement["preflight"],
            status="failed",
            failure="signal",
            components={
                name: dict(command=argv, owned_processes_stopped=True, cleanup_error=None)
                for name, argv in command.items()
            },
        )
        components.write_report(directory / "lifecycle.json", lifecycle)
    components.write_report(control / "launch.json", launch)
    return tmp_path, report, launch


def test_failed_cleanup_membership_and_command_budgets(failed_records):
    directory, report, launch = failed_records
    assert not (directory / "component-execution/ready.json").exists()
    assert components.failed_launch(directory, report) == launch
    assert components.failed_cleanup_budgets(launch, 1) == (180, 321)
    larger = copy.deepcopy(launch)
    larger["tasks"][0]["commands"] = {str(i): [] for i in range(10)}
    assert components.failed_cleanup_budgets(larger, 1) == (330, 471)
    components.write_report(directory / "component-execution/ready.json", {})
    assert components.failed_launch(directory, report) == launch
    for field in ("hostname", "role", "preflight", "commands", "trainer_ranks"):
        changed = copy.deepcopy(launch)
        changed["tasks"][0][field] = None
        components.write_report(directory / "component-execution/launch.json", changed)
        with pytest.raises((ValueError, TypeError)):
            components.failed_launch(directory, report)


@pytest.mark.parametrize(
    "fault", ["missing", "partial", "stale", "preflight", "command", "unclean", "empty", "stopped"]
)
def test_failed_cleanup_coordinator_records_only_valid_attempts(failed_records, monkeypatch, fault):
    directory, report, launch = failed_records
    components.failed_launch(directory, report)
    monkeypatch.setattr(components, "failed_cleanup_budgets", lambda *args: (0, 0))
    path = directory / "component-execution/tasks/0/lifecycle.json"
    value = json.loads(path.read_text())
    if fault == "missing":
        path.unlink()
    elif fault == "partial":
        path.write_text('{"task":')
    else:
        if fault == "stale":
            value["observation_id"] = "old"
        elif fault == "preflight":
            value["preflight"] = {}
        elif fault == "command":
            value["components"]["trainer"]["command"] = []
        elif fault == "unclean":
            value["components"]["trainer"].update(owned_processes_stopped=False, cleanup_error="injected stop error")
        elif fault == "empty":
            value["components"] = {}
        elif fault == "stopped":
            value.update(status="stopped", failure=None)
            components.write_report(path.parent / "failure.json", {"failure": "later peer failure"})
        components.write_report(path, value)
    before = path.read_bytes() if path.exists() else None
    result = components.finish_failed_components(directory, report, 1, launch)
    valid = fault in {"unclean", "empty", "stopped"}
    assert len(result["task_receipts"]) == (3 if valid else 2)
    assert result["failure"].startswith("original failure")
    if fault in {"unclean", "empty"}:
        assert "unclean" in result["failure"]
    elif not valid:
        assert "barrier incomplete" in result["failure"]
    assert (path.read_bytes() if path.exists() else None) == before
    assert components.finish_failed_components(directory, copy.deepcopy(report), 0, launch) == result


@pytest.mark.parametrize(
    "fault", ["initial", "missing", "partial", "foreign", "negative", "out_of_range", "duplicate", "changed_pin"]
)
def test_failed_cleanup_peer_rejects_nonterminal_or_unbound_release(failed_records, monkeypatch, fault):
    directory, report, launch = failed_records
    components.failed_launch(directory, report)
    monkeypatch.setattr(components, "failed_cleanup_budgets", lambda *args: (0, 0))
    terminal = components.finish_failed_components(directory, copy.deepcopy(report), 1, launch)
    output = directory / "run-completion.json"
    if fault == "initial":
        terminal.update(failure=None, task_receipts=None)
    elif fault == "foreign":
        terminal["source"] = {"content_sha256": "foreign"}
    elif fault in {"negative", "out_of_range"}:
        terminal["task_receipts"][0]["task"] = -1 if fault == "negative" else 3
    elif fault == "duplicate":
        terminal["task_receipts"].append(terminal["task_receipts"][0])
    elif fault == "changed_pin":
        terminal["task_receipts"][0]["lifecycle"]["sha256"] = "changed"
    components.write_report(output, terminal)
    if fault == "missing":
        output.unlink()
    elif fault == "partial":
        output.write_text('{"status":')
    before = output.read_bytes() if output.exists() else None
    result = components.finish_failed_components(directory, report, 0, launch)
    assert "coordinator release timed out" in result["failure"]
    assert (
        json.loads((directory / "component-execution/tasks/0/failure.json").read_text())["failure"] == result["failure"]
    )
    assert (output.read_bytes() if output.exists() else None) == before


def test_failed_cleanup_retries_transient_records(failed_records, monkeypatch):
    directory, report, launch = failed_records
    components.failed_launch(directory, report)
    path = directory / "component-execution/tasks/0/lifecycle.json"
    original = path.read_bytes()
    path.write_text('{"task":')
    sleeps = []

    def visible(_):
        sleeps.append(True)
        path.write_bytes(original)

    monkeypatch.setattr(components.time, "sleep", visible)
    result = components.finish_failed_components(directory, report, 1, launch)
    assert sleeps == [True] and len(result["task_receipts"]) == 3
    assert result["failure"] == "original failure"
