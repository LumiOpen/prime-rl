# Recover a retained native checkpoint

Prepared recovery creates a fresh schema-2 native BF16 NCCL attempt from one
explicit retained interval. It restores the model, ordinary AdamW state,
scheduler, trainer Progress, trainer RNG and orchestrator TrainSource state.
In-flight rollouts and dispatcher buffers are discarded. Work after the selected
checkpoint may be replayed; this is not bitwise replay of an asynchronous run.

The supported boundary is one trainer rank, fixed TP1/DP1 policy roster, one
unchanged FSDP topology, no optimizer CPU offload, no judge/evaluation, and owned
finite nonempty training environments. A small dense HF Qwen3 model must fit
the trainer device. This is not a memory-feasible ordinary AdamW Prelude9B
deployment. The four-rank NCCL services recipe is a separate fresh-run input;
its multi-rank/judge checkpoint recovery is not implemented here. CPU checkpoint
proofs do not qualify GPU loading, collectives, model fit or numerical behavior.

Use the explicit example in
[`configs/recovery/native-small-model`](../configs/recovery/native-small-model).
Its horizon is eight updates and its checkpoint interval is three. Selecting
step three leaves five updates in the new attempt. The original total horizon
must stay unchanged, with at least three remaining updates; five is recommended
to leave the ordinary lag gate before the final-batch exemption. Startup at
retained step N has zero optimizer updates in the new attempt and cannot count
as trained-policy evidence. Completion still requires a real request from a
subsequent trained transfer.

## Prepare a recovery-capable source attempt

Keep authored `ckpt.resume_step = "None"` in both components. Author the same
positive `ckpt.interval`, `keep_last = "None"` and `keep_interval = "None"` in
trainer and orchestrator. Full state and the normal final export are required;
no skip flags or weights-only saves are accepted. These settings retain every
checkpoint until the operator has sealed the desired stopped attempt.

Copy and fill `recovery-inputs.example.json`. Each environment's resolved name
must have explicit local `source_roots`, `data_roots`, `data_identity` and a
nonempty `attestation`. Canonical absolute roots are byte-inventoried; declare
the installed environment source and all relevant local inputs, including local
exclusion files. Use `data_identity = "verified_local_bytes"` only when actual
local data files are declared. Use `"caller_attested"` for generated or remote
inputs whose bytes cannot be retained locally. Inventory coverage and its
association with the environment are always caller-declared, even when every
declared byte is verified. Runtime module identity alone does not inventory
installed environment packages. Exact server `info()` values and task counts
are captured and must match on restore.

```bash
uv run python -m prime_rl.utils.prepare_components \
  --trainer trainer.toml --orchestrator orchestrator.toml \
  --inference inference.toml --deployment deployment.toml \
  --bindings paths.json --pin-parent --recovery recovery-inputs.json \
  --output /absolute/shared/new-source-attempt
```

Preparation writes pinned `recovery.json` and `plan.recovery` into the handoff.
Normal prepared execution owns the reserved `PRIME_RL_PREPARED_RECOVERY` control;
do not author or inherit it. Each interval emits launch-bound trainer and
orchestrator checkpoint receipts only after their save succeeds. Trainer capture
inventories the complete DCP checkpoint and RNG sidecar. Repeated hashing reads
all retained bytes and adds synchronous I/O; no performance claim is made.
The orchestrator snapshots Progress before the thread hop and never replaces
an existing recovery snapshot. Its forced-exit cleanup does not overwrite an
interval checkpoint.

## Seal a stopped interval and prepare a new attempt

Wait for every owned component to stop and for every task to publish its
`lifecycle.json`, including process ownership and successful cleanup. Sealing
requires a failed/incomplete run-completion report, exact launch and preflight
records, and stopped evidence for the entire source roster. Hard node loss
without those records is unsupported. A checkpoint directory or a `STABLE`
marker alone is insufficient.

```bash
uv run python -m prime_rl.utils.checkpoint_recovery \
  /absolute/shared/new-source-attempt --step 3 \
  --output /absolute/shared/sealed-step-3.json

uv run python -m prime_rl.utils.prepare_components \
  --trainer trainer.toml --orchestrator orchestrator.toml \
  --inference inference.toml --deployment deployment.toml \
  --bindings new-placement-paths.json --pin-parent \
  --recovery /absolute/shared/sealed-step-3.json \
  --output /absolute/shared/new-recovered-attempt
```

There is no implicit latest step or same-output resume. Both role configs retain
`resume_step = None`. The native control selects explicit retained paths, read
through the checkpoint managers' `load_from_path` methods; all new saves go to
the new output tree. No checkpoint copies or links into a writable destination
are created. Preserve the stopped source and all earlier retained source chains.

Native source, runtime, parent, scientific settings, environment inputs, roster,
checkpoint interval and total horizon must match. The explicit placement
allowlist covers output paths, NCCL host/port, client endpoints, server host/port
and network interface bindings. Changing model, world size, optimizer settings,
seed, reward/data recipe, retention or horizon fails preparation. New observation
IDs, engines and communicators are required by ordinary prepared ownership.

The seal checks full-state DCP metadata and each referenced storage extent,
trainer/orchestrator receipt identities, saved RNG and stopped source ownership.
Launch, post-load and completion revalidate the retained bytes and derive the
manifest again from the stopped source evidence. Missing or altered artifacts
fail; historical HF weights without optimizer/scheduler/Progress/RNG/TrainSource
state cannot be converted into a recovery checkpoint.

## Restored evidence and limits

The native trainer load kind is `native_trainer_restored_checkpoint` at step N.
Loaded Progress, scheduler epoch and all nonempty AdamW state steps must equal N.
Python, NumPy, torch CPU and local CUDA RNG restore immediately before the resumed
loop, after model/runtime/provider/dataloader setup. Only checkpoint RNG state at
that boundary is claimed. Other orchestrator RNG, vLLM sampling RNG and GPU
determinism are not restored or established.

TrainSource restore validates exact version, seed, task roster/counts, task-order
permutations or allowed first-epoch exclusion subset, cursors, epochs and RNG.
It raises instead of using the ordinary warning-and-reset fallbacks. Both ordinary
and recovery-enabled trainer interval checkpoints include the completed step's
token/sample totals; metric arithmetic and final totals are unchanged. Orchestrator interval
Progress retains its native `step = N+1` and its existing telemetry-save timing;
its counters are not a recovered lifetime total.

Completion joins optimizer/token/native evidence for N+1 through the original
`max_steps`, both restore receipts, final saves and normal terminal closure. The
report adds `recovery`; `updates.steps` remains the original absolute horizon,
with `updates.first_step` and `updates.attempt_updates` identifying this attempt.
The report stays unqualified. Fresh attempts without recovery retain their
existing report shape.

Multi-rank recovery needs explicit per-rank RNG and save/load receipts, fixed
rank/device mapping, all-rank restore/progress joins and separate-process
distributed DCP tests with sharded model/optimizer state and failure cases.
Judge-enabled recovery additionally needs the frozen judge and service/input
identity contract. Neither extension follows from the one-rank CPU proof.
