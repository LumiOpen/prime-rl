"""Unchanged pure lifecycle helpers extracted from diagnostic_supervision.py; no model imports."""

import os
import signal
import time
from pathlib import Path


class Stop(RuntimeError):
    def __init__(self, reason, outcome="failed"):
        super().__init__(reason)
        self.outcome = outcome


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
