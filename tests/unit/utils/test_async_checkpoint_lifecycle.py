import os
import signal
import subprocess

import pytest

from prime_rl.utils import async_checkpoint_lifecycle as lifecycle
from prime_rl.utils.async_checkpoint_owned import OwnedProcesses


def terminal_roles():
    return {
        "processes": [
            {
                "role": role,
                "returncode": 143 if role == "policy-1" else 0,
                "pid": 100 + index,
                "owned_processes": {str(100 + index): 200 + index},
                "owned_processes_stopped": True,
                "cleanup_events": [
                    {
                        "operation": "pidfd_send_signal",
                        "pid": 100 + index,
                        "starttime_ticks": 200 + index,
                        "signal": 15,
                        "outcome": "sent",
                    }
                ],
            }
            for index, role in enumerate(("trainer", "orchestrator", "policy-0", "policy-1"))
        ]
    }


def test_completed_policy_signal_requires_exact_owned_shutdown_attribution():
    report = terminal_roles()
    assert lifecycle.completed_exit_receipts(report)["policy-1"]["accepted_as"] == "supervised_policy_sigterm"
    report["processes"][-1]["cleanup_events"][0]["starttime_ticks"] += 1
    with pytest.raises(ValueError, match="exact owned-parent"):
        lifecycle.completed_exit_receipts(report)


@pytest.mark.parametrize("role", ["trainer", "orchestrator"])
def test_supervised_shutdown_cannot_replace_native_worker_success(role):
    report = terminal_roles()
    next(row for row in report["processes"] if row["role"] == role)["returncode"] = 143
    with pytest.raises(ValueError, match="native completion requires exit zero"):
        lifecycle.completed_exit_receipts(report)


@pytest.mark.parametrize("code", [1, 2, -9, 137, 139])
def test_policy_failure_cannot_be_reclassified_as_intentional_sigterm(code):
    report = terminal_roles()
    report["processes"][-1]["returncode"] = code
    with pytest.raises(ValueError, match="unexpected nonzero"):
        lifecycle.completed_exit_receipts(report)


def command(code):
    return lifecycle.launch_args("-c", code)


def test_service_exit_is_failure_and_owned_shutdown_does_not_claim_success_early(tmp_path):
    entries = []
    receipts = []
    try:
        entry = lifecycle.start_owned(
            "policy-0",
            command("pass"),
            lifecycle.cpu_environment(os.environ),
            tmp_path,
            tmp_path,
            receipts,
            entries,
            OwnedProcesses,
        )
        entry[0].wait(timeout=10)
        assert receipts[0]["owned_processes_stopped"] is False
        with pytest.raises(ValueError, match="unexpectedly"):
            lifecycle.check_entries(entries, {"trainer", "orchestrator"}, tmp_path, lifecycle.stop)
    finally:
        for entry in entries:
            lifecycle.stop(*entry)
    assert receipts[0]["owned_processes_stopped"] is True


def test_spawn_interruption_keeps_handle_available_for_cleanup(tmp_path, monkeypatch):
    original = subprocess.Popen

    def spawn(*args, **kwargs):
        process = original(*args, **kwargs)
        os.kill(os.getpid(), signal.SIGTERM)
        return process

    monkeypatch.setattr(subprocess, "Popen", spawn)

    def interrupt(sig, frame):
        raise lifecycle.Interrupted("injected post-spawn signal")

    previous = signal.signal(signal.SIGTERM, interrupt)
    entries = []
    receipts = []
    try:
        with pytest.raises(lifecycle.Interrupted):
            lifecycle.start_owned(
                "trainer",
                command("import time;time.sleep(60)"),
                lifecycle.cpu_environment(os.environ),
                tmp_path,
                tmp_path,
                receipts,
                entries,
                OwnedProcesses,
            )
        assert entries[0][0] is not None and receipts[0]["owned_processes_stopped"] is False
    finally:
        signal.signal(signal.SIGTERM, previous)
        for entry in entries:
            lifecycle.stop(*entry)
    assert receipts[0]["owned_processes_stopped"] is True


LOOP_DONE = "Orchestrator step loop done in 1s"

BOUNDED_EXIT = "Orchestrator shutdown did not complete within 300s; forcing process exit. Training artifacts are already persisted."


def test_clean_parent_exit_with_detached_owned_child_requires_verified_cleanup(tmp_path):
    # Exercise real setsid/reparenting: orderly parent exit does not reap this child.
    terminal = "Orchestrator finished."
    child_file = tmp_path / "child.pid"
    child_code = (
        f"import os,time;from pathlib import Path;Path({str(child_file)!r}).write_text(str(os.getpid()));time.sleep(60)"
    )
    parent_code = (
        f"import os,subprocess,time;from pathlib import Path;"
        f"subprocess.Popen({command(child_code)!r},start_new_session=True);"
        f"\nwhile not Path({str(child_file)!r}).exists():time.sleep(.01)\n"
        f"print({LOOP_DONE!r},flush=True);print({terminal!r},flush=True)"
    )
    entries = []
    receipts = []
    outsider = subprocess.Popen(command("import time;time.sleep(60)"), start_new_session=True)
    try:
        entry = lifecycle.start_owned(
            "orchestrator",
            command(parent_code),
            lifecycle.cpu_environment(os.environ),
            tmp_path,
            tmp_path,
            receipts,
            entries,
            OwnedProcesses,
        )
        entry[0].wait(timeout=10)
        child = int(child_file.read_text())
        assert child in entry[2].refresh()
        result = lifecycle.check_entries(entries, {"trainer", "orchestrator"}, tmp_path, lifecycle.stop)
        assert result == {"orchestrator"}
        assert entry[2].refresh() == set()
        assert receipts[0]["owned_processes_stopped"] is True
        assert str(child) in receipts[0]["owned_at_parent_exit"]
        # uv may forward the signal before the helper reaches its Python child.
        assert any(
            str(event["pid"]) in receipts[0]["owned_at_parent_exit"] and event["outcome"] == "sent"
            for event in receipts[0]["cleanup_events"]
        )
        assert receipts[0]["native_shutdown"]["native_teardown_completed"] is True
        assert outsider.poll() is None
    finally:
        for entry in entries:
            lifecycle.stop(*entry)
        outsider.terminate()
        outsider.wait(timeout=10)


@pytest.mark.parametrize(
    "log,error",
    [
        (BOUNDED_EXIT, "clean native"),
        ("Orchestrator interrupted after 1s — forcing cleanup (not a clean exit)\n" + BOUNDED_EXIT, "interrupted"),
        (LOOP_DONE, "terminal shutdown"),
        ("Orchestrator finished.\n" + LOOP_DONE, "precedes"),
        (LOOP_DONE + "\n" + BOUNDED_EXIT, "timed out"),
        (LOOP_DONE + "\nOrchestrator finished.\n" + BOUNDED_EXIT, "timed out"),
    ],
)
def test_exit_zero_is_not_sufficient_native_completion(log, error):
    with pytest.raises(ValueError, match=error):
        lifecycle.orchestrator_terminal(log)


@pytest.mark.parametrize("cleanup", ["no_op", "failure"])
def test_cleanup_cannot_hide_living_descendant_or_its_own_failure(tmp_path, cleanup):
    child_file = tmp_path / "child.pid"
    child_code = (
        f"import os,time;from pathlib import Path;Path({str(child_file)!r}).write_text(str(os.getpid()));time.sleep(60)"
    )
    parent_code = (
        f"import os,subprocess,time;from pathlib import Path;"
        f"subprocess.Popen({command(child_code)!r},start_new_session=True);"
        f"\nwhile not Path({str(child_file)!r}).exists():time.sleep(.01)\n"
        f'print({LOOP_DONE!r},flush=True);print("Orchestrator finished.",flush=True)'
    )
    entries = []
    receipts = []
    try:
        entry = lifecycle.start_owned(
            "orchestrator",
            command(parent_code),
            lifecycle.cpu_environment(os.environ),
            tmp_path,
            tmp_path,
            receipts,
            entries,
            OwnedProcesses,
        )
        entry[0].wait(timeout=10)

        def reject(*args):
            raise RuntimeError("injected cleanup failure")

        with pytest.raises(
            ValueError if cleanup == "no_op" else RuntimeError,
            match="descendants remain" if cleanup == "no_op" else "injected cleanup failure",
        ):
            lifecycle.check_entries(
                entries, {"trainer", "orchestrator"}, tmp_path, (lambda *args: None) if cleanup == "no_op" else reject
            )
        assert entry[2].refresh()
        assert receipts[0]["owned_processes_stopped"] is False
    finally:
        for entry in entries:
            lifecycle.stop(*entry)


def test_native_terminal_markers_cannot_hide_nonzero_parent_exit(tmp_path):
    code = f'print({LOOP_DONE!r});print("Orchestrator finished.");raise SystemExit(2)'
    entries = []
    receipts = []
    try:
        entry = lifecycle.start_owned(
            "orchestrator",
            command(code),
            lifecycle.cpu_environment(os.environ),
            tmp_path,
            tmp_path,
            receipts,
            entries,
            OwnedProcesses,
        )
        entry[0].wait(timeout=10)
        with pytest.raises(ValueError, match="unexpectedly: 2"):
            lifecycle.check_entries(entries, {"trainer", "orchestrator"}, tmp_path, lifecycle.stop)
    finally:
        for entry in entries:
            lifecycle.stop(*entry)
