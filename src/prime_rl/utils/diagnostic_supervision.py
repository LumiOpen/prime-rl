"""Linux process lifecycle for native diagnostic runs; callers own scientific checks.

Call from the main thread. The inspector supplies ``scan(final=False)`` and
``metrics``; this module neither selects numerical thresholds nor qualifies runs.
"""

import hashlib
import json
import math
import os
import signal
import subprocess
import tempfile
import time
import traceback
import uuid
from pathlib import Path


class Stop(RuntimeError):
    def __init__(self, reason, outcome="failed"):
        super().__init__(reason)
        self.outcome = outcome


class Incomplete(Stop):
    """Missing terminal evidence after an interrupted attempt."""


class FinalDrainTimeout(Stop):
    """Final evidence collection exceeded its operational budget."""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def process_snapshot(required=()):
    result = {}
    paths = set(Path("/proc").glob("[0-9]*/stat")) | {Path(f"/proc/{pid}/stat") for pid in required}
    for path in paths:
        try:
            fields = path.read_text().rsplit(") ", 1)[1].split()
            result[int(path.parent.name)] = (int(fields[1]), int(fields[19]), fields[0])
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as error:
            if int(path.parent.name) in required:
                raise PermissionError(
                    error.errno, f"Reading owned process identity {path}: {error.strerror}"
                ) from error
        except OSError as error:
            raise OSError(error.errno, f"Reading process identity {path}: {error.strerror}") from error
    return result


def live_thread_group(pid, state):
    if state != "Z":
        return True
    try:
        return any(path.name != str(pid) for path in Path(f"/proc/{pid}/task").iterdir())
    except (FileNotFoundError, ProcessLookupError):
        return False


class OwnedProcesses:
    """Track PID start times so cleanup cannot signal a reused unrelated PID."""

    def __init__(self, root_pid, ownership_id, *, marker_name="PRIME_RL_SUPERVISOR_ID"):
        self.root_pid = root_pid
        self.ownership_marker = f"{marker_name}={ownership_id}".encode()
        self.known = {}
        self.cleanup_pids = set()
        self.cleanup_events = []
        self.refresh()

    def refresh(self):
        required = set(self.known) | ({self.root_pid} if self.root_pid is not None else set())
        snapshot = process_snapshot(required)
        if self.root_pid in snapshot and self.root_pid not in self.known:
            self.known[self.root_pid] = snapshot[self.root_pid][1]
        roots = {pid for pid, start in self.known.items() if pid in snapshot and snapshot[pid][1] == start}
        # Components can start separate sessions and outlive a parent between polls.
        for pid in snapshot:
            try:
                path = Path(f"/proc/{pid}/environ")
                if path.stat().st_uid == os.getuid() and self.ownership_marker in path.read_bytes().split(b"\0"):
                    roots.add(pid)
            except (FileNotFoundError, ProcessLookupError):
                continue
            except PermissionError as error:
                if pid in roots:
                    raise PermissionError(
                        error.errno, f"Reading owned process marker {path}: {error.strerror}"
                    ) from error
            except OSError as error:
                raise OSError(error.errno, f"Reading ownership marker {path}: {error.strerror}") from error
        while True:
            children = {pid for pid, (parent, _, _) in snapshot.items() if parent in roots}
            if children <= roots:
                break
            roots |= children
        for pid in roots:
            self.known[pid] = snapshot[pid][1]
        return {pid for pid in roots if live_thread_group(pid, snapshot[pid][2])}

    def terminate(self, timeout=20):
        signaled = self.cleanup_pids
        failures = {}

        def retain_failure(operation, pid, sig, error):
            key = (operation, pid, self.known[pid], int(sig), error.errno)
            if key not in failures:
                event = {
                    "operation": operation,
                    "pid": pid,
                    "starttime_ticks": self.known[pid],
                    "signal": int(sig),
                    "outcome": "failed",
                    "errno": error.errno,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                failures[key] = event
                self.cleanup_events.append(event)

        until = time.monotonic() + timeout
        while active := self.refresh():
            sig = signal.SIGTERM if time.monotonic() < until else signal.SIGKILL
            for pid in active:
                if sig == signal.SIGTERM and pid in signaled:
                    continue
                operation = "pidfd_open"
                try:
                    descriptor = os.pidfd_open(pid)
                    try:
                        operation = "recheck_process_identity"
                        current = process_snapshot({pid}).get(pid)
                        if current is not None and current[1] == self.known[pid]:
                            operation = "pidfd_send_signal"
                            signal.pidfd_send_signal(descriptor, sig)
                            signaled.add(pid)
                            self.cleanup_events.append(
                                {
                                    "operation": operation,
                                    "pid": pid,
                                    "starttime_ticks": self.known[pid],
                                    "signal": int(sig),
                                    "outcome": "sent",
                                }
                            )
                    except ProcessLookupError:
                        pass
                    except OSError as error:
                        retain_failure(operation, pid, sig, error)
                    finally:
                        try:
                            os.close(descriptor)
                        except OSError as error:
                            retain_failure("pidfd_close", pid, sig, error)
                except ProcessLookupError:
                    pass
                except OSError as error:
                    # A per-target failure must not prevent cleanup of other
                    # independently verified owned processes. It never becomes
                    # success, even if that target exits by another mechanism.
                    retain_failure(operation, pid, sig, error)
            if time.monotonic() >= until + 5:
                raise Stop(
                    "Owned native processes survived cleanup; per-target failures=" + repr(list(failures.values()))
                )
            time.sleep(0.05)
        if failures:
            raise Stop("Owned-process cleanup had syscall failures: " + repr(list(failures.values())))
        return sorted(signaled)


def supervise(
    command,
    inspector,
    deadline,
    report_path,
    config_path,
    config_sha256,
    env=None,
    poll_interval=1,
    shutdown_grace=30,
    binding=None,
    final_drain_timeout_seconds=30,
    require_consumed_reload=True,
):
    report_path = Path(report_path)
    if not math.isfinite(final_drain_timeout_seconds) or final_drain_timeout_seconds <= 0:
        raise ValueError("Final drain timeout must be finite and positive")
    if type(require_consumed_reload) is not bool:
        raise ValueError("Consumed reload requirement must be explicit boolean")
    if signal.getitimer(signal.ITIMER_REAL)[0]:
        raise Stop("Supervisor cannot replace an existing process alarm")
    # Reserve the exact report before launching any native work.
    stream = report_path.open("x")
    stream.write('{"status":"supervisor_started"}\n')
    stream.flush()
    started = time.time()
    ownership_id = str(uuid.uuid4())
    process = owned = None
    outcome, reason, observation_result = (
        "awaiting_independent_completion_checks",
        None,
        None,
    )
    cleanup_pids, cleanup_error, cleanup_traceback = [], None, None
    owned_processes_stopped = None
    interrupted_once = False
    previous_handlers = {
        sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGALRM)
    }

    def interrupted(sig, frame):
        nonlocal interrupted_once
        if interrupted_once:
            return
        interrupted_once = True
        if sig == signal.SIGALRM:
            raise Stop("Predeclared absolute cutoff reached", "inconclusive_budget_exhausted")
        raise Stop(f"Supervisor interrupted by signal {sig}")

    def preserve_failure(error):
        nonlocal outcome, reason
        new_reason = f"{type(error).__name__}: {error}"
        if outcome == "awaiting_independent_completion_checks" or (
            not isinstance(error, Incomplete) and (not isinstance(error, Stop) or error.outcome.startswith("failed"))
        ):
            outcome = error.outcome if isinstance(error, Stop) else "failed"
            reason = new_reason if reason is None else reason + " | " + new_reason

    try:
        for sig in previous_handlers:
            signal.signal(sig, interrupted)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.time()))
        process_env = dict(os.environ if env is None else env, PRIME_RL_SUPERVISOR_ID=ownership_id)
        process = subprocess.Popen(command, env=process_env, start_new_session=True)
        owned = OwnedProcesses(process.pid, ownership_id)
        while process.poll() is None:
            owned.refresh()
            if sha(config_path) != config_sha256:
                raise Stop("Authored config changed while native processes were running")
            inspector.scan()
            time.sleep(poll_interval)
        # Read terminal guard/numeric evidence before assigning a lingering-child cause.
        inspector.scan()
        grace_end = min(deadline, time.time() + shutdown_grace)
        while owned.refresh() and time.time() < grace_end:
            inspector.scan()
            time.sleep(min(poll_interval, 0.1))
        if owned.refresh():
            raise Stop("Native parent exited while owned child processes remained after grace")
        owned_processes_stopped = True
        if sha(config_path) != config_sha256:
            raise Stop("Authored config changed before final collection")
        if process.returncode != 0:
            raise Stop(f"Native launcher exited {process.returncode}")
        interrupted_once = True
    except BaseException as error:
        interrupted_once = True
        signal.setitimer(signal.ITIMER_REAL, 0)
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        reason = f"{type(error).__name__}: {error}"
        outcome = error.outcome if isinstance(error, Stop) else "failed"
        try:
            # The marker can recover post-exec children. A pre-exec child may
            # not yet have it, so a lost Popen handle cannot prove full cleanup.
            if owned is None:
                owned = OwnedProcesses(None if process is None else process.pid, ownership_id)
            cleanup_pids = owned.terminate()
            if process is not None:
                process.wait(timeout=5)
            else:
                raise Stop("Native launch handle unavailable; pre-exec process ownership remains unknown")
            owned_processes_stopped = True
        except BaseException as error:
            cleanup_error = f"{type(error).__name__}: {error}"
            cleanup_traceback = traceback.format_exc()
            if owned is not None:
                cleanup_pids = sorted(owned.cleanup_pids)
            outcome = "failed"
            reason += " | cleanup: " + cleanup_error
    finally:
        interrupted_once = True
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        signal.setitimer(signal.ITIMER_REAL, 0)

        def drain_expired(sig, frame):
            raise FinalDrainTimeout("Final evidence drain exceeded its declared timeout")

        signal.signal(signal.SIGALRM, drain_expired)
        try:
            signal.setitimer(signal.ITIMER_REAL, final_drain_timeout_seconds)
            try:
                # One shared budget covers both scans and their error handling.
                try:
                    inspector.scan()
                except FinalDrainTimeout:
                    raise
                except Exception as error:
                    preserve_failure(error)
                observation_result = inspector.scan(final=True)
                final_drain_error = None
                if (
                    outcome == "awaiting_independent_completion_checks"
                    and require_consumed_reload
                    and observation_result["samples_from_observed_trainer_reload"] == 0
                ):
                    outcome = "inconclusive_no_observed_reload"
            except Exception as error:
                final_drain_error = f"{type(error).__name__}: {error}"
                preserve_failure(error)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        except FinalDrainTimeout as error:
            # A one-shot alarm may arrive while handling another scan failure
            # or entering the timer-disabling finally block.
            signal.setitimer(signal.ITIMER_REAL, 0)
            final_drain_error = f"{type(error).__name__}: {error}"
            preserve_failure(error)
        report = {
            "schema_version": 1,
            "qualification": "UNQUALIFIED_DIAGNOSTIC",
            "outcome": outcome,
            "reason": reason,
            "native_exit_code": None if process is None else process.returncode,
            "elapsed_seconds": time.time() - started,
            "final_drain_error": final_drain_error,
            "final_drain_timeout_seconds": final_drain_timeout_seconds,
            "owned_processes_stopped": owned_processes_stopped,
            "cleanup_pids": cleanup_pids,
            "cleanup_error": cleanup_error,
            "cleanup_traceback": cleanup_traceback,
            "cleanup_events": [] if owned is None else owned.cleanup_events,
            "supervisor_ownership_id": ownership_id,
            "token_metrics": inspector.metrics,
            "observation": observation_result,
            "binding": binding,
            "native_command": list(command),
            "require_consumed_reload": require_consumed_reload,
            "optimizer_completion_verified": False,
            "export_and_evaluation_verified": False,
            "release_eligible": False,
            "descendant_reuse": False,
        }
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                dir=report_path.parent,
                prefix=".supervisor-report-",
                delete=False,
            ) as final_stream:
                json.dump(report, final_stream, indent=2)
                final_stream.write("\n")
                final_stream.flush()
                os.fsync(final_stream.fileno())
                temporary_report = final_stream.name
            os.replace(temporary_report, report_path)
        finally:
            stream.close()
            for sig, previous in previous_handlers.items():
                signal.signal(sig, previous)
    return report
