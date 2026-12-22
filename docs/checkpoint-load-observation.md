# Observe checkpoint restoration

The optional checkpoint observer checks the model and AdamW state actually loaded
by each trainer rank, plus the saved scheduler and progress counters. Every trainer
rank and the orchestrator must match before resumed training proceeds. A failed or
missing observation stops the run.

This is an instrumented diagnostic. Record its source revision with the run. It
does not verify RNG restoration, data-source cursors, pending rollouts, or exact
replay of an asynchronous training trajectory.

Use fresh output directories. Copy the chosen trainer DCP and orchestrator
`progress.pt` checkpoint into those directories without writable links to the
original. Preserve the original checkpoint. Set both native configurations to the
same explicit `ckpt.resume_step`; retain the intended training horizon. Do not copy
old rollout, broadcast, or control buffers.

Before starting any role, prepare a plan against the copied checkpoint using the
same source and runtime that will run the diagnostic:

```bash
uv run python -m prime_rl.utils.checkpoint_observation \
  --checkpoint /new-run/trainer/checkpoints/step_2/trainer \
  --orchestrator-checkpoint /new-run/trainer/run_default/checkpoints/step_2/orchestrator/progress.pt \
  --trainer-output /new-run/trainer \
  --orchestrator-output /new-run/trainer/run_default \
  --output /new-run/load-plan.json \
  --receipts /new-run/load-receipts \
  --launch-id UNIQUE-LAUNCH-ID --world-size 4 --step 2
```

The command hashes the checkpoint files and derives exact state expectations from
the saved tensors and scalar values. It prints the plan's SHA256. Set both variables
for the trainer and orchestrator launches:

```bash
export PRIME_RL_CHECKPOINT_OBSERVATION_PLAN=/new-run/load-plan.json
export PRIME_RL_CHECKPOINT_OBSERVATION_SHA256=PRINTED_SHA256
```

No variables means normal execution. Partial activation, skipped state restoration,
stale receipts, different sources or output paths, missing roles, and mismatched
state fail the diagnostic. The receipt wait is bounded by `--timeout-seconds`
(default 600). Keep the outer run supervisor's timeout and owned-process cleanup.

Supported observations use a single-run interval checkpoint and unwrapped PyTorch AdamW with every model parameter in
the optimizer. Tensor dtype, global shape and local shard offsets must match a
saved DCP chunk; reshaped or resharded checkpoint layouts are rejected. The union of
rank observations must cover all saved chunks. Saved counter values are compared
directly, including interval checkpoints whose counters precede the latest metric
update. The saved trainer step must equal the selected resume step; the saved
orchestrator step must be the following step, as recorded after shipping the
interval batch. This does not change optimization or reduction dtypes.

Archive the plan, all role receipts, native logs and output artifacts with the
normal completion evidence. A matched load receipt proves restoration at that
point; final updates, weight reloads, checkpoint exports and terminal cleanup still
need their own checks.
