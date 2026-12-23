# Run an observed async checkpoint resume

This bounded diagnostic resumes a completed four-update run from its step-2
checkpoint. It uses the original scientific configuration, observes actual loaded
state, performs updates 3 and 4, and retains final checkpoints, exports and cleanup
evidence. It uses the stock async/NCCL path with the opt-in checkpoint observer;
record its source as `instrumented-stock-499`.
Preparation verifies that every written TOML reloads to the validated configuration
and rejects derived paths that still point into the prior run's output directories.

A campaign or execution adapter supplies a pinned JSON request. The native operator
provides two commands:

```bash
uv run python -m prime_rl.utils.async_checkpoint_resume prepare --request request.json
uv run python -m prime_rl.utils.async_checkpoint_resume run --prepared /experiment/prepared
```

Preparation is CPU work. Launch it in the selected runtime with GPU visibility
disabled. Run the second command inside the allocation and retain an outer wall-time
limit and cgroup containment. The operator supplies both observation variables to
all child roles and supervises their exact owned process identities.

The fresh namespace contains:

| Path | Owner and purpose |
| --- | --- |
| `source/native` | Execution adapter stages the reviewed native source, read-only. |
| `source/SOURCE-INVENTORY.json` | File hashes, executable bits and symlink targets for that source. |
| `inputs` | Pinned baseline configuration snapshots and other launch inputs. |
| `output/trainer/checkpoints/step_2/trainer` | Independent, read-only copies of DCP metadata and every payload. |
| `output/trainer/run_default/checkpoints/step_2/orchestrator/progress.pt` | Independent, read-only copy of saved orchestrator Progress. |
| `prepared` | Operator creates configuration derivations, load plan and role receipts. |
| `runtime` | Operator creates runtime identity records; adapters can place writable caches here afterward. |
| `output/operator` | Operator creates native role logs and terminal result. |

Keep `prepared`, `runtime` and `output/operator` absent before preparation or launch.
Seed only the listed checkpoint files: no old transport, control, rollout or
broadcast directories. Copies must have separate inodes and no hardlinks. Make the
copied files and their two leaf directories read-only. Mount originals read-only;
the operator hashes original and copied state before and after execution, including
failure. Retention cleanup is disabled for this diagnostic.

The request uses schema `prime-rl-stock-async-resume-v1` and supplies:

- A unique `launch_id`, absolute `namespace`, source/observer revisions, and the
  source inventory path and hash.
- `baseline_configs`: path and hash for the completed run's trainer, orchestrator
  and two policy configurations. `parent_model` and `assets` pin the existing local
  released parent and dataset paths. Mount those snapshots read-only.
- `original_checkpoint`: original trainer directory, every trainer file hash, and
  the original orchestrator Progress path and hash.
- `runtime`: Python executable, immutable container/dependency file hashes, and
  exact versions of torch, vLLM, Transformers, Triton and flash-attn. Its `pythonpath`
  list supplies read-only runtime dependency directories, such as an installed
  dependency overlay; these follow the fresh native source and environment paths.
- `role_environment`: explicit execution placement for each role, including CPU-only
  visibility for the orchestrator. Cluster paths and device assignments belong here.
- `timeout_seconds` for the run, up to 14,400; `observation_timeout_seconds` for load
  and fingerprint collection, up to 1,800. Leave the outer allocation time for
  preparation, artifact hashing and final cleanup as well.

Completion requires five matching load receipts, exactly updates 3/4, stable token
exports from all four trainer ranks, and final optimizer/HF artifacts. Startup
transfer has its own evidence: all trainer ranks announce policy v2, the
orchestrator completes its ordered startup protocol, and both policy servers return
HTTP 200 for their single weight-update RPC. No later watcher reload is expected
under this horizon. A policy's intentional SIGTERM exit requires the exact owned
parent's successful signal receipt; trainer and orchestrator must exit zero.

These records show the bounded restoration and execution path. They do not qualify
training/inference numerics, inference tensor identity, export equivalence, learning
quality, RNG/data-cursor restoration, or exact asynchronous trajectory replay.
Keep those checks separate from this stock diagnostic contract.
