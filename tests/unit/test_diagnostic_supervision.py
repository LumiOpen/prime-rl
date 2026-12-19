"""Real CPU processes exercise deadline, final collection and owned cleanup."""

import errno
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from prime_rl.utils import diagnostic_supervision as supervision


class Inspector:
    def __init__(self):
        self.metrics = []

    def scan(self, final=False):
        if final:
            return {"samples_from_observed_trainer_reload": 1}


def run(tmp_path, inspector=None, command=None, deadline_seconds=3, **kwargs):
    config = tmp_path / "config.toml"
    config.write_text("max_steps=7\n")
    return supervision.supervise(
        command or [sys.executable, "-c", "pass"],
        inspector or Inspector(),
        time.time() + deadline_seconds,
        tmp_path / "report.json",
        config,
        supervision.sha(config),
        poll_interval=0.01,
        final_drain_timeout_seconds=0.1,
        **kwargs,
    )


def test_complete_native_lifetime_retains_separate_qualification(tmp_path):
    report = run(tmp_path)
    assert report["outcome"] == "awaiting_independent_completion_checks"
    assert report["native_exit_code"] == 0
    assert report["owned_processes_stopped"] is True
    assert report["final_drain_error"] is None
    assert report["optimizer_completion_verified"] is False
    assert report["export_and_evaluation_verified"] is False
    assert report["release_eligible"] is False
    assert json.loads((tmp_path / "report.json").read_text()) == report


@pytest.mark.parametrize("require_consumed_reload", [True, False])
def test_explicit_no_rollout_diagnostic_retains_operation_scope(tmp_path, require_consumed_reload):
    class NoRollouts(Inspector):
        def scan(self, final=False):
            return {"samples_from_observed_trainer_reload": 0, "operation": "final_sampler_readback"}

    command = [sys.executable, "-c", "pass"]
    report = run(tmp_path, NoRollouts(), command=command, require_consumed_reload=require_consumed_reload)
    expected = (
        "inconclusive_no_observed_reload" if require_consumed_reload else "awaiting_independent_completion_checks"
    )
    assert report["outcome"] == expected
    assert report["native_command"] == command
    assert report["require_consumed_reload"] is require_consumed_reload
    assert report["observation"]["samples_from_observed_trainer_reload"] == 0


@pytest.mark.parametrize("final_only", [False, True])
def test_slow_collection_is_bounded_before_and_after_deadline(tmp_path, final_only):
    class SlowInspector(Inspector):
        def scan(self, final=False):
            if not final_only or final:
                time.sleep(10)
            return super().scan(final)

    previous = signal.getsignal(signal.SIGALRM)
    started = time.monotonic()
    report = run(tmp_path, SlowInspector(), deadline_seconds=0.3)
    assert time.monotonic() - started < 3
    assert report["outcome"] == "failed"
    if not final_only:
        assert "cutoff" in report["reason"]
    assert "FinalDrainTimeout" in report["final_drain_error"]
    assert report["owned_processes_stopped"] is True
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
    assert signal.getsignal(signal.SIGALRM) is previous
    assert json.loads((tmp_path / "report.json").read_text()) == report


def test_scientific_stop_survives_slow_final_drain_and_cleans_child(tmp_path):
    class FailedInspector(Inspector):
        calls = 0

        def scan(self, final=False):
            self.calls += 1
            if self.calls == 1:
                raise supervision.Stop("fixed scientific limit exceeded")
            time.sleep(10)

    started = time.monotonic()
    report = run(tmp_path, FailedInspector(), [sys.executable, "-c", "import time; time.sleep(30)"])
    assert time.monotonic() - started < 3
    assert report["outcome"] == "failed"
    assert "fixed scientific limit exceeded" in report["reason"]
    assert "FinalDrainTimeout" in report["reason"]
    assert report["native_exit_code"] == -signal.SIGTERM
    assert report["cleanup_pids"]
    assert report["owned_processes_stopped"] is True
    assert not any(Path(f"/proc/{pid}").exists() for pid in report["cleanup_pids"])


def test_one_final_budget_covers_both_scans(tmp_path):
    class SlowAfterStop(Inspector):
        calls = 0

        def scan(self, final=False):
            self.calls += 1
            if self.calls == 1:
                raise supervision.Stop("primary failure")
            time.sleep(0.07)
            return super().scan(final)

    report = run(tmp_path, SlowAfterStop())
    assert "FinalDrainTimeout" in report["final_drain_error"]
    assert "primary failure" in report["reason"]


def test_late_scientific_failure_cannot_improve_a_budget_stop(tmp_path):
    class LateFailure(Inspector):
        calls = 0

        def scan(self, final=False):
            self.calls += 1
            if self.calls == 1:
                raise supervision.Stop("no remaining budget", "inconclusive_budget_exhausted")
            raise supervision.Stop("late nonfinite token")

    report = run(tmp_path, LateFailure())
    assert report["outcome"] == "failed"
    assert "late nonfinite token" in report["reason"]


def test_existing_report_blocks_launch(tmp_path):
    report = tmp_path / "report.json"
    report.write_text("retained\n")
    with pytest.raises(FileExistsError):
        run(tmp_path, command=["must-not-launch"])
    assert report.read_text() == "retained\n"


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_drain_timeout_blocks_launch(tmp_path, timeout):
    with pytest.raises(ValueError, match="finite and positive"):
        supervision.supervise(
            ["must-not-launch"],
            Inspector(),
            time.time() + 5,
            tmp_path / "report.json",
            tmp_path / "missing-config",
            "missing",
            final_drain_timeout_seconds=timeout,
        )
    assert not (tmp_path / "report.json").exists()


def test_signals_during_final_collection_preserve_report(tmp_path):
    class SignalInspector(Inspector):
        final_scans = 0

        def scan(self, final=False):
            if final:
                self.final_scans += 1
                if self.final_scans == 1:
                    os.kill(os.getpid(), signal.SIGTERM)
                    os.kill(os.getpid(), signal.SIGHUP)
            return super().scan(final)

    report = run(tmp_path, SignalInspector())
    assert report["outcome"] == "awaiting_independent_completion_checks"
    assert json.loads((tmp_path / "report.json").read_text()) == report


def start_time(pid):
    return int(Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[19])


def test_real_nonleader_pidfd_error_does_not_skip_other_owned_child():
    ready, stop = threading.Event(), threading.Event()
    tids = []

    def thread():
        tids.append(threading.get_native_id())
        ready.set()
        stop.wait(10)

    worker = threading.Thread(target=thread)
    worker.start()
    assert ready.wait(2)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
    try:
        target = tids[0]
        with pytest.raises(OSError) as failure:
            os.pidfd_open(target)
        assert failure.value.errno == errno.EINVAL
        owned = supervision.OwnedProcesses.__new__(supervision.OwnedProcesses)
        owned.known = {pid: start_time(pid) for pid in [target, child.pid]}
        owned.cleanup_pids = set()
        owned.cleanup_events = []
        calls = iter([[target, child.pid], []])
        owned.refresh = lambda: next(calls)
        with pytest.raises(supervision.Stop, match="syscall failures"):
            owned.terminate(timeout=1)
        assert child.wait(timeout=2) == -signal.SIGTERM
        assert child.pid in owned.cleanup_pids
        assert any(row["pid"] == target and row.get("errno") == errno.EINVAL for row in owned.cleanup_events)
    finally:
        stop.set()
        worker.join(2)
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=2)


def test_reused_pid_is_not_signaled():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
    try:
        owned = supervision.OwnedProcesses.__new__(supervision.OwnedProcesses)
        owned.known = {child.pid: start_time(child.pid) - 1}
        owned.cleanup_pids = set()
        owned.cleanup_events = []
        calls = iter([[child.pid], []])
        owned.refresh = lambda: next(calls)
        assert owned.terminate(timeout=1) == []
        assert child.poll() is None
    finally:
        child.terminate()
        child.wait(timeout=2)


def test_cleanup_error_keeps_unknown_native_exit_and_primary_failure(tmp_path, monkeypatch):
    original = supervision.OwnedProcesses.terminate

    def fail_after_cleanup(owned):
        original(owned, timeout=1)
        raise OSError(errno.EINVAL, "retained cleanup failure")

    class FailedInspector(Inspector):
        def scan(self, final=False):
            raise supervision.Stop("primary scientific failure")

    monkeypatch.setattr(supervision.OwnedProcesses, "terminate", fail_after_cleanup)
    report = run(tmp_path, FailedInspector(), [sys.executable, "-c", "import time; time.sleep(30)"])
    assert report["outcome"] == "failed"
    assert "primary scientific failure" in report["reason"]
    assert "Errno 22" in report["cleanup_error"]
    assert report["native_exit_code"] is None
    assert report["owned_processes_stopped"] is None
    assert report["cleanup_events"]
    for pid in report["cleanup_pids"]:
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass


def test_unknown_process_read_error_retains_path_and_errno(monkeypatch):
    owner = supervision.OwnedProcesses.__new__(supervision.OwnedProcesses)
    owner.root_pid = None
    owner.ownership_marker = b"absent-marker"
    owner.known = {}
    target = os.getpid()
    monkeypatch.setattr(supervision, "process_snapshot", lambda required=(): {target: (1, start_time(target), "S")})
    original = Path.read_bytes

    def fail(path):
        if str(path) == f"/proc/{target}/environ":
            raise OSError(errno.EINVAL, "injected proc read failure")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", fail)
    with pytest.raises(OSError, match=f"/proc/{target}/environ") as failure:
        owner.refresh()
    assert failure.value.errno == errno.EINVAL
    assert owner.known == {}


@pytest.mark.parametrize("known", [False, True])
def test_unreadable_known_process_identity_is_not_a_clean_exit(monkeypatch, known):
    target = os.getpid()
    original = Path.read_text

    def unreadable(path, *args, **kwargs):
        if str(path) == f"/proc/{target}/stat":
            raise PermissionError(errno.EACCES, "unreadable stat")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", unreadable)
    if known:
        with pytest.raises(PermissionError, match="owned process identity"):
            supervision.process_snapshot({target})
    else:
        assert target not in supervision.process_snapshot()


@pytest.mark.parametrize("known", [False, True])
def test_unreadable_known_process_marker_is_not_a_clean_exit(monkeypatch, known):
    target = os.getpid()
    owner = supervision.OwnedProcesses.__new__(supervision.OwnedProcesses)
    owner.root_pid = target if known else None
    owner.known = {target: start_time(target)} if known else {}
    owner.ownership_marker = b"absent-marker"
    monkeypatch.setattr(supervision, "process_snapshot", lambda required=(): {target: (1, start_time(target), "S")})
    original = Path.read_bytes

    def unreadable(path):
        if str(path) == f"/proc/{target}/environ":
            raise PermissionError(errno.EACCES, "unreadable environ")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    if known:
        with pytest.raises(PermissionError, match="owned process marker"):
            owner.refresh()
    else:
        assert owner.refresh() == set()


def test_pidfd_close_cannot_mask_primary_send_error(monkeypatch):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
    try:
        owner = supervision.OwnedProcesses.__new__(supervision.OwnedProcesses)
        owner.known = {child.pid: start_time(child.pid)}
        owner.cleanup_pids = set()
        owner.cleanup_events = []
        calls = iter([[child.pid], []])
        owner.refresh = lambda: next(calls)
        close = os.close

        def bad_send(*args):
            raise OSError(errno.EINVAL, "send failed")

        def bad_close(fd):
            close(fd)
            raise OSError(errno.EIO, "close failed")

        with monkeypatch.context() as patch:
            patch.setattr(signal, "pidfd_send_signal", bad_send)
            patch.setattr(os, "close", bad_close)
            with pytest.raises(supervision.Stop, match="syscall failures"):
                owner.terminate(timeout=0.1)
        assert [(row["operation"], row["errno"]) for row in owner.cleanup_events] == [
            ("pidfd_send_signal", errno.EINVAL),
            ("pidfd_close", errno.EIO),
        ]
        assert child.poll() is None
    finally:
        child.terminate()
        child.wait(timeout=2)


def test_late_alarm_during_failure_formatting_preserves_report_and_handlers(tmp_path):
    class SlowFailure(supervision.Stop):
        def __str__(self):
            time.sleep(1)
            return "late failure"

    class LateInspector(Inspector):
        def scan(self, final=False):
            if final:
                raise SlowFailure("deferred failure formatting")
            return super().scan(final)

    signals = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGALRM)
    previous = {sig: signal.getsignal(sig) for sig in signals}
    started = time.monotonic()
    report = run(tmp_path, LateInspector())
    assert time.monotonic() - started < 3
    assert "FinalDrainTimeout" in report["final_drain_error"]
    assert report["outcome"] == "failed"
    assert json.loads((tmp_path / "report.json").read_text()) == report
    assert {sig: signal.getsignal(sig) for sig in signals} == previous
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0


@pytest.mark.parametrize("incomplete", [False, True])
def test_first_final_collection_stop_is_not_lost(tmp_path, incomplete):
    class DrainInspector(Inspector):
        def scan(self, final=False):
            if not final and getattr(signal.getsignal(signal.SIGALRM), "__name__", None) == "drain_expired":
                if incomplete:
                    raise supervision.Incomplete("missing evidence")
                raise supervision.Stop("retained inconclusive stop", "inconclusive_fixture")
            return super().scan(final)

    report = run(tmp_path, DrainInspector())
    assert report["outcome"] == ("failed" if incomplete else "inconclusive_fixture")
    assert ("missing evidence" if incomplete else "retained inconclusive stop") in report["reason"]
    assert report["observation"]["samples_from_observed_trainer_reload"] == 1


@pytest.mark.parametrize("first", [0, 1])
def test_one_final_observation_controls_the_reported_outcome(tmp_path, first):
    class ChangingInspector(Inspector):
        final_scans = 0

        def scan(self, final=False):
            if final:
                self.final_scans += 1
                return {"samples_from_observed_trainer_reload": first if self.final_scans == 1 else 1 - first}

    inspector = ChangingInspector()
    report = run(tmp_path, inspector)
    assert inspector.final_scans == 1
    assert report["observation"]["samples_from_observed_trainer_reload"] == first
    assert report["outcome"] == (
        "awaiting_independent_completion_checks" if first else "inconclusive_no_observed_reload"
    )


def test_zombie_leader_with_live_thread_is_owned_and_terminated():
    code = (
        "import ctypes,threading,time; "
        "threading.Thread(target=lambda:time.sleep(20)).start(); "
        "ctypes.CDLL(None).pthread_exit(None)"
    )
    child = subprocess.Popen([sys.executable, "-c", code])
    try:
        until = time.monotonic() + 3
        while time.monotonic() < until:
            state = supervision.process_snapshot().get(child.pid)
            if state and state[2] == "Z":
                break
            assert child.poll() is None
            time.sleep(0.01)
        else:
            pytest.fail("Fixture did not produce its zombie thread-group leader before deadline")
        owned = supervision.OwnedProcesses(child.pid, "cpu-live-thread-fixture")
        assert child.pid in owned.refresh()
        assert child.pid in owned.terminate(timeout=0.3)
        assert child.wait(timeout=2) == -signal.SIGTERM
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=2)


def test_lost_preexec_launch_handle_keeps_cleanup_unknown(tmp_path, monkeypatch):
    children = []

    def interrupted_popen(*args, **kwargs):
        pid = os.fork()
        if pid == 0:
            time.sleep(10)
            os._exit(0)
        children.append(pid)
        raise supervision.Stop("launch interrupted before Popen returned")

    monkeypatch.setattr(subprocess, "Popen", interrupted_popen)
    try:
        report = run(tmp_path)
        assert report["outcome"] == "failed"
        assert report["native_exit_code"] is None
        assert report["owned_processes_stopped"] is None
        assert "pre-exec process ownership remains unknown" in report["cleanup_error"]
        assert children[0] not in report["cleanup_pids"]
    finally:
        for pid in children:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)


def test_alarm_arriving_while_disabling_drain_timer_cannot_escape(tmp_path, monkeypatch):
    original = signal.setitimer
    delivered = False
    previous = signal.getsignal(signal.SIGALRM)

    def at_boundary(timer, seconds, *args):
        nonlocal delivered
        handler = signal.getsignal(signal.SIGALRM)
        if seconds == 0 and getattr(handler, "__name__", None) == "drain_expired" and not delivered:
            delivered = True
            signal.raise_signal(signal.SIGALRM)
        return original(timer, seconds, *args)

    monkeypatch.setattr(signal, "setitimer", at_boundary)
    report = run(tmp_path)
    assert delivered
    assert "FinalDrainTimeout" in report["final_drain_error"]
    assert report["outcome"] == "failed"
    assert json.loads((tmp_path / "report.json").read_text()) == report
    assert signal.getsignal(signal.SIGALRM) is previous
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0


def test_immediate_alarm_while_arming_drain_preserves_report(tmp_path, monkeypatch):
    original = signal.setitimer
    delivered = False
    previous = signal.getsignal(signal.SIGALRM)

    def at_arming(timer, seconds, *args):
        nonlocal delivered
        handler = signal.getsignal(signal.SIGALRM)
        if seconds > 0 and getattr(handler, "__name__", None) == "drain_expired" and not delivered:
            delivered = True
            signal.raise_signal(signal.SIGALRM)
        return original(timer, seconds, *args)

    monkeypatch.setattr(signal, "setitimer", at_arming)
    report = run(tmp_path)
    assert delivered
    assert "FinalDrainTimeout" in report["final_drain_error"]
    assert report["outcome"] == "failed"
    assert json.loads((tmp_path / "report.json").read_text()) == report
    assert signal.getsignal(signal.SIGALRM) is previous
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
