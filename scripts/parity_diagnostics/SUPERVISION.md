# Bound a native diagnostic run

`prime_rl.utils.diagnostic_supervision.supervise` owns the local process lifetime
and report. The caller supplies its scientific inspector and already prepared
native command, configuration hash and absolute deadline. It does not choose
training settings, acceptance thresholds, allocation policy or a retry.

```python
from prime_rl.utils.diagnostic_supervision import Incomplete, Stop, supervise

report = supervise(
    native_command,
    inspector,  # scan(final=False), scan(final=True), and a metrics list
    absolute_deadline_seconds,
    new_report_path,
    native_config_path,
    native_config_sha256,
    env=prepared_environment,
    binding=prepared_binding,
    final_drain_timeout_seconds=30,
)
```

Call this from the main thread on Linux with pidfd support. There must be no
existing process alarm. The report path is reserved before launch. Ownership is
tracked with an inherited random marker and PID start times; cleanup signals only
verified owned processes through pidfds. One target's syscall failure is retained
and does not skip other independently verified targets. Unexpected process-table
read failures remain cleanup failures, including unreadable identities or markers
for known owned processes. Unreadable unrelated processes may be skipped. A
descriptor-close failure retains the preceding signal/read failure separately.
There is no numeric-PID signal fallback.

The native deadline covers training and child shutdown. After a
stop, cleanup runs before final collection. The live and terminal scans share a separate
bounded collection budget; a collection timeout cannot erase an earlier
scientific failure or prevent writing the terminal report. Original signal
handlers are restored. Choose a final-drain budget that fits the allocation's
remaining collection time.

Zombie thread-group leaders with live worker threads still count as running.
If launch is interrupted before `Popen` returns its handle, marker-based cleanup
may recover post-exec children, but pre-exec ownership remains unknown. The report
records a cleanup failure and never claims that all owned processes stopped.
Independently inspect and clean the scheduler step in that case; unrelated new
children of the supervisor are never adopted as owned.

A zero native exit, stopped owned processes and completed observation are only
permission to perform independent completion checks. Token exports are produced
before `optimizer.step`; they do not establish the final update. Run the
[checkpoint audit](checkpoint_audit/README.md) only after independently successful
terminal evidence, then evaluate that exact audited export with the evaluator's
native API. Audit, evaluation and release eligibility remain separate. A null
native exit code means unknown, including when cleanup failed before reaping.

CPU regression tests (no training conftest):

Ordinary RL requires consumed samples from an observed reload. The separate
final-export readback command sets `require_consumed_reload=False`, because it
requests no rollout samples; its inspector and final collector instead require
the explicit generation-1 comparison and closed engine. The supervisor retains
this choice and its actual command. This changes no ordinary numerical or
consumption rule and does not itself qualify the diagnostic result.

```bash
uv run python -m pytest --noconftest -q tests/unit/test_diagnostic_supervision.py
```
