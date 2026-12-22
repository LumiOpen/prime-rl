# Check environments before training

Run the check in the container and environment you will use for training:

```bash
uv run python -m prime_rl.utils.preflight_envs \
  --orchestrator orchestrator.toml --bindings paths.json \
  --output env-preflight
```

Use the same authored orchestrator template and bindings as your run. Omit
`--bindings` for a config with no placeholders. The output directory must be new.
No policy or judge model is launched, and no rollout is requested.

The command starts each configured training and evaluation environment through
the ordinary native startup path, requests its task count, and closes the
servers it owns. `result.json` reports task availability, the first-epoch effect
of training exclusions, and cleanup status. Per-environment logs live under
`logs/train` and `logs/eval`. External environment servers stay running.

Set `startup_timeout` on an environment to bound taskset loading and the first
worker response; the default is 600 seconds. A dead owned server fails promptly.
A broker whose worker never responds fails at that deadline with its log tail.
Owned servers and their spawned Verifiers workers are stopped after failure or cancellation,
including workers that ignore SIGTERM. Cleanup allows 20 seconds before SIGKILL
and five seconds to confirm exit; the interpreter must provide Linux pidfd APIs.
Synchronous group shutdown shares the grace period and retains each environment's
full confirmation window.

Infinite training tasksets are supported. Add `--require-finite` when your
experiment needs finite inputs. Training environments with zero tasks fail.
Excluding every task preserves the native sampler's full-pool fallback and
reports it explicitly; exclusions do not change sampling weights.

A passing result establishes startup and task availability for the checked
runtime. It does not establish all-worker pool readiness, reward correctness,
successful model requests, or future worker health.
