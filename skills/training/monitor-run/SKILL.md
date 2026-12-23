---
name: monitor-run
description: Monitor an ongoing prime-rl training run — find the output directory, tail logs, check key metrics, inspect SLURM jobs, and restart safely. Use when asked to check on a run, debug training, or investigate performance.
---

# Monitor a run

## Runbook

### On launch

Before allocating training GPUs, check the authored environment roster in the
same runtime with `uv run python -m prime_rl.utils.preflight_envs --orchestrator
orchestrator.toml --bindings paths.json --output env-preflight`. Add
`--require-finite` when the experiment requires finite tasksets. The result
retains task counts, the first-epoch effect of configured exclusions, and cleanup
status. It does not exercise rollouts or qualify a judge/model.

Each environment's `startup_timeout` bounds both address discovery and the first
worker's `info` response. Startup errors identify the environment and its log;
inspect that log before trying again. Broker health alone cannot establish worker
readiness. A failed partial startup closes previously started local environments;
external servers are never stopped. This check does not establish that every
worker in an elastic pool can serve future requests.

1. Find the output dir and read the resolved configs at `{output_dir}/configs/` (start with `rl.toml`).
2. Confirm all processes are alive and the run is making progress.
3. Write the initial summary into `{output_dir}/STATUS.md`.

### Recurring check-ins

Default cadence: **1 hour** (researcher can override). At each check-in:

1. Confirm processes are alive.
2. Grep logs for errors/warnings; note current step and key metrics.
3. **Append** an entry to `{output_dir}/STATUS.md` (never overwrite):

```markdown
## YYYY-MM-DD HH:MM UTC

**Step**: {current_step} / {max_steps}
**Health**: {Healthy | Degraded | Down}

**Progress**: reward/mean, seq_len, truncation, eval scores, env-specific metrics.
**Stability**: entropy, mismatch_kl, grad_norm — flag spikes.
**Performance**: trainer vs orchestrator step time, env lag, inference pressure.

**Notes**: anything unusual (errors, restarts, hangs). Omit if nothing notable.
```

In W&B, each project auto-gets an **"overview" saved view** (train / eval / stability / performance sections) on its first run — use it for a quick check instead of the auto-generated default workspace.

### Inspecting a completed checkpoint

After the training processes have stopped and the checkpoint is immutable, use the
[CPU checkpoint audit](../../../scripts/parity_diagnostics/checkpoint_audit/README.md)
to check supported AdamW DCP checkpoints and their HF exports. Retain the report
and per-tensor records; a passing artifact audit does not establish training or
trainer/sampler numerical qualification.

### Restarting a run

**Never restart unless the researcher explicitly asked.** Confirm the exact restart command and the conditions that warrant one.

**Never** run kill or launch commands from your own shell. Dispatch them to the tmux **Launcher** window so the researcher sees what was executed:

```bash
SESSION=$(tmux display-message -p '#S')
tmux send-keys -t "$SESSION:Launcher" 'your command here' Enter
```

After a restart, verify all processes are back up and progress resumed before the next check-in.

---

## Reference

### Where to find things

- `scripts/tmux.sh` launches the run with a `Launcher` window in the named tmux session. The Claude window receives the output dir and session name in its appended prompt — if either is missing, **ask** rather than guess.
- `{output_dir}/configs/` — resolved TOMLs (`rl.toml` has the full picture).
- `{output_dir}/logs/` — see below.
- `{output_dir}/rollouts/step_N/{train,eval}/` — saved rollout traces (see Traces below).

### Logs

```
{output_dir}/logs/
├── trainer.log                # rank 0 stdout
├── orchestrator.log           # orchestrator stdout
├── inference.log              # vLLM stdout
├── trainer/
│   ├── node_*.log             # per-node (multi-node only)
│   └── torchrun/              # per-rank stdout/stderr
├── inference/
│   ├── node_*.log             # per-node (multi-node only)
│   └── router_0.log           # vllm-router per replica (multi-node only)
└── envs/{train,eval}/{env_name}.log    # one log file per env
```

Usually tailing `trainer.log`, `orchestrator.log`, and `inference.log` is enough. Drop into per-node or per-rank logs only when debugging. All logs are loguru with `HH:mm:ss  LEVEL  message`; levels: `DEBUG`, `INFO`, `SUCCESS`, `WARNING`, `ERROR`.

Scan for problems:

```bash
grep -E "WARNING|ERROR" {output_dir}/logs/{trainer,orchestrator,inference}.log
grep -E "WARNING|ERROR" {output_dir}/logs/envs/{train,eval}/*.log
```

### Metrics

All metrics print to the console log (and W&B when configured).

**Progress** — orchestrator log. Rollout metrics are keyed `{scope}/{subset}/<metric>/<stat>`: `scope` is `train/agg` (all train envs) or `train/<env>` (`eval/<env>` for eval); `subset` is `all` (every rollout) or `effective` (post-filter).

| Metric | Description |
|--------|-------------|
| `train/agg/all/reward/mean` | mean training reward (per env: `train/<env>/all/reward/mean`) |
| `train/agg/all/num_total_tokens/mean` | avg tokens per rollout (also `num_input_tokens`, `num_output_tokens`) |
| `train/agg/all/num_turns/mean` | avg turns per rollout (multi-turn only) |
| `train/agg/all/is_truncated/mean` | fraction truncated |
| `train/agg/all/has_error/mean` | fraction errored (per-type under `train/agg/all/error/<type>`; also `dispatcher/errored/{train,eval}`) |
| `train/<env>/all/metrics/<name>/mean` | env-specific metrics (e.g. pass rate) |
| `eval/<env>/all/{avg@k,pass@k}` | eval scores when configured |

**Stability** — trainer log:

| Metric | Description |
|--------|-------------|
| `mismatch_kl/{all,env}/{mean,std,max}` | KL between trainer and (old) inference policy over trainable tokens |
| `entropy/{all,env}/{mean,std,max}` | policy entropy over trainable tokens |
| `masked_advantage_{positive,negative}/mean` | fraction of DPPO-masked tokens with +/- advantage |
| `optim/grad_norm` | spikes may precede divergence |

**Performance** — trainer and orchestrator step independently, so comparing step times shows who's waiting on whom.

| Source | Metric | Description |
|--------|--------|-------------|
| trainer | `time/step` | total trainer step |
| trainer | `time/wait_for_batch` | **high → orchestrator is bottleneck** |
| trainer | `time/forward_backward`, `time/broadcast_weights`, `time/save_ckpt` | phase timings |
| trainer | `perf/throughput`, `perf/mfu` | tokens/s and MFU % |
| orchestrator | `time/step`, `time/save_ckpt` | phase timings |
| orchestrator | `time/wait_for_policy` | **high → trainer is bottleneck** |
| orchestrator | `dispatcher/off_policy_level_{mean,max}`, `dispatcher/inflight_{train,eval}`, `dispatcher/groups_in_flight`, `dispatcher/queued/eval` | dispatcher / async state |
| env server | event loop lag (min/mean/p90/p99/max), active task distribution | periodic |

For live vLLM stats, query Prometheus directly:

```bash
curl -s http://localhost:8000/metrics | grep -E "num_requests|gpu_cache_usage"
# vllm:num_requests_running, vllm:num_requests_waiting, vllm:gpu_cache_usage_perc (→1.0 = KV cache saturated)
```

### Traces

```
{output_dir}/rollouts/step_N/{train,eval}/all/traces.jsonl        # appended per rollout as it completes
{output_dir}/rollouts/step_N/{train,eval}/effective/traces.jsonl  # written per finalized batch / eval epoch
```

JSONL files of `vf.Trace` records (training tensors excluded). `all` gets every completed
rollout the moment it arrives — errored, filtered, and never-batched ones included — so it's
crash-durable; `effective` gets the clean subset that went into the step's train batch (eval:
the non-errored epoch cohort; multiple eval envs share the step file). Each record carries
`run` (`{type, id, step}`; for eval, `step` is the trigger step), `verifiers` (producing build),
`agent` (model, sampling, harness), and `runtime` (config + provisioned resource id, e.g. the
sandbox id), plus `env_name`, `group_id`, and `policy_version` under `info`.

```bash
wc -l {output_dir}/rollouts/step_42/train/{all,effective}/traces.jsonl
jq '.rewards' {output_dir}/rollouts/step_42/train/effective/traces.jsonl
jq 'select(.errors != []) | {id, env: .info.env_name, runtime}' {output_dir}/rollouts/step_*/train/all/traces.jsonl
```

The binary batches consumed by the trainer still live at `{output_dir}/rollouts/step_N/train_rollouts.bin`, next to the trace subtrees.

### Common failure modes

A few warnings are normal. Escalate when errors are persistent, growing, or hit a large fraction of rollouts.

- **Env workers**: exceptions in env code, timeouts, sandbox errors, OOM kills (most common source — runs user code).
- **Orchestrator**: empty/errored rollout spikes, weight-broadcast failures, checkpoint errors.
- **Trainer**: NCCL/CUDA errors, OOM, NaN loss or gradients.
- **Inference**: NCCL/CUDA errors, OOM, request timeouts.

### Process tree

All processes use `setproctitle` so they're visible in `ps`/`htop`/`pstree`:

```
PRIME-RL::Launcher
├── PRIME-RL::Inference          (vLLM server, GPU 0)
├── PRIME-RL::Orchestrator       (CPU-only)
│   └── Verifiers::EnvServer     (ZMQ env server per environment)
│       └── Verifiers::EnvWorker0..N
├── torchrun
│   └── PRIME-RL::Trainer        (GPU 1+)
└── tail trainer.log
```

For multi-node runs, trainer and inference processes are on separate nodes — use `srun` or `ssh` to inspect them.

### Bounded diagnostic supervision

For block-zero length-sensitive diagnosis, select explicit logical positions with
`capture_block0_positions` and follow
[the native boundary contract](../../../scripts/parity_diagnostics/BLOCK0_BOUNDARIES.md).
Keep checkpoint and sampler generation fixed across full/short/full and reversed
requests. Join copied rows by token IDs, positions and native forward/load receipts;
the first differing boundary is localization evidence, not a numerical fix.

When that boundary is a linear projection, follow
[the full native linear operand contract](../../../scripts/parity_diagnostics/LINEAR_OPERANDS.md).
Retain actual Q/O input/output and resident weights under the same load receipt,
observe the executed terminal call, and keep the selected-row evidence. Replay
the full retained input and its exact prefix before changing any numerical knob.
Any optional BF16 reduction flag intervention belongs to a labeled replay arm
with guaranteed restoration; it is not a production setting change.
An explicitly authorized follow-up may compare the captured BLAS preference with
the native hipBLAS-family preference using `replay_linear_blas.py`. Preserve the
original capture source pins, restore the exact previous preference enum, and
record all other controls unchanged. A preference receipt is not an actual
library/algorithm trace; global batch-invariance mode is a separate intervention.

A separately authorized full-model follow-up uses `ModelBlasDiagnosticWorker`
on one B load with native/changed/restored request blocks. Inspect worker-owned
preference receipts and every model-forward selector observation, join the raw
request/load context, and confirm exact enum restoration. Keep all trainer
settings unchanged. If a submitted request lacks confirmed terminal output,
terminate its owned engine and retain restoration as unconfirmed. A fixed-forward
improvement does not replace fixed/reloaded/cached-rollout qualification.

Set each native parity request's trainer and sampler `producer_revision` to the
exact 40-character lowercase Git commit containing the executed source. Keep
archive hashes and diagnostic labels in separate source receipts. Native
preflight rejects malformed revisions before creating output or copying assets;
retain rejected captures unchanged and use a fresh request for another run.

For an explicitly selected all-layer BF16 shared-FA2 parity capture, follow
[the native diagnostic contract](../../../scripts/parity_diagnostics/SHARED_FA2_PARITY.md).
Inspect separate intervention and trainer-provider journal events alongside the
unchanged weight-load receipts. Require complete fixed/reloaded/rollout evidence
and actual decode coverage; retain raw per-token comparisons and rejected cases.
The paged-KV gather path supplies no serving-performance claim. Do not loosen
tolerances or change trainer optimization/reduction dtypes to obtain a pass.

If that ordinary request explicitly selects `diagnostic_blas_preference="cublas"`,
it must also select `diagnostic_sampler_linear="torch"`. Require the same BLAS
selection in both native runtime profiles, the declared sampler-only skinny
disable before child import, actual TunableOp disabled getters, and inactive
AITER/tgemm/triton bypasses with pinned dispatch/apply/head sources. Check actual sampler
getter receipts across all A/B/B loads and request boundaries, and every trainer
rank's activation/forward/optimizer receipts in each phase. This preference lasts
for the owned diagnostic process, including trainer backward and recomputation;
forced termination does not establish restoration or OS semaphore cleanup. Keep
the inherited parent/child runtime environment and original numerical criteria.
The sampler skinny variable is the sole declared child-environment exception;
retain its inherited and selected values. Treat this as a combined intervention.
No ordinary training, serving-performance or numerical-correctness claim follows
from matched preferences alone.

For ordinary RL explicitly selecting `native_bf16`, follow
[the native runtime contract](../../../docs/native_bf16.md). Require matched
ops-generated recipe pins, authored `request_drain`, generation-zero installation,
reload/cache acknowledgment and a subsequent sampled request, all-rank paired
forward/optimizer receipts, final saves and terminal adapter closure. Use the
separate `run_prepared` native completion join; missing control receipts fail the
run. Keep qualification unassessed until numerical, export and evaluation checks
pass for the actual schedule. Do not apply the FP32-specific resident readback
contract to BF16 or change science, head, optimization/reduction dtypes or parent.
For schema-2, also join each trainer rank to its task-local owned process and
retain every task's preflight/lifecycle receipts. Confirm
`configured.native_bf16` matches both effective component configs. The same
native receipt verifier must succeed across the separated journals; ordinary
completion alone is insufficient. The standalone runtime-stack CLI observes its
own process and does not attest loaded trainer/sampler libraries or transport.

For an already completed stationary cohort, use
[captured-rollout scoring](../../../docs/captured-rollout-scoring.md) to compare
the original token arrays with the trainer. Retain all authored cases, including
zero-reward and filtered groups. Do not re-encode text, truncate completions,
replace missing sampled probabilities with zero, or reuse fixed-score/reload
journals as rollout evidence. Keep the existing numerical policy. Treat reviewed
source-derived sampling settings separately from server-observed receipts;
missing prospective metadata alone does not justify replacing the captured
population. Absent client sampling settings are acceptable only for one retained
call with a complete, source-bound server-resolved receipt that passes the
unwarped temperature-1 checks. Keep the absent client observation explicit in the
result; source-derived conventions still require retained client settings, and
retained client fields must agree with the resolved controls. A numerical pass
does not establish reload or learning stability.
Before scoring, require each policy engine's terminal journal and the cohort
controller's durable `request_consistency_close_acknowledged` receipt. The native
cohort cleanup writes these acknowledgements and lists them in
`policy_closure_acknowledgements`. A retained API response alone cannot replace
a missing journal acknowledgement. Preserve such a capture's yield evidence;
do not manufacture an acknowledgement or label it ready for scoring.

For a predeclared diagnostic, use
[`diagnostic_supervision.supervise`](../../../scripts/parity_diagnostics/SUPERVISION.md)
with the prepared inspector and native command. Keep scientific thresholds in the
inspector. Reserve time for cleanup and bounded final collection inside the
allocation. A failed or incomplete terminal report blocks checkpoint handoff;
retain unknown exit codes and the original scientific failure even if cleanup or
collection also fails. A token export alone does not prove an optimizer update.
