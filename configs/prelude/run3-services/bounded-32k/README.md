# Bounded Prelude RL at 32K

Single-node, 8-GPU qualification recipe using Run 3d's nine reward arms at 32,768 policy context (4 trainer GPUs, 2 independent policy replicas, 1 TP2/DP1 frozen judge at 49,152 context). See [PROVENANCE.json](PROVENANCE.json) for exact recipe scope and settings.

## Prerequisites

- **Provisioned runtime:** Set `RUNTIME_PYTHON` to a provisioned native interpreter with your qualified BF16 provider ([BF16 operator guide](https://github.com/OpenEuroLLM/post-training-hub/blob/c339f85/integrations/prime-rl/OPERATOR_BF16.md)). Do not run `uv sync`.
- **Bindings & parent:** Copy this directory and fill `bindings.example.json` as `paths.json` with local immutable datasets, runtime hashes, local endpoints, and an explicit policy parent (SFT v3 or exported RL weights do not restore Run 2 optimizer state).
- **Preflight:** Run the [native environment preflight](../../../../docs/environment-preflight.md) and choose cohort tasks and admission thresholds before viewing outputs.

## 1. Prepare once

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" \
  python -m prime_rl.utils.prepare_components \
  --trainer trainer.toml --orchestrator orchestrator.toml \
  --inference inference.toml --judge judge.toml --deployment deployment.toml \
  --bindings paths.json --pin-parent --output /shared/experiment/prepared
```

To test interruption/restore, pass `--recovery recovery-inputs.json` (real local inventories for all nine arms) during this step and follow [checkpoint recovery](../../../../docs/checkpoint-recovery.md).

## 2. Check rollout yield (stationary)

On the assigned 8-GPU node, screen rollout yield before training:

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" \
  python -m prime_rl.utils.run_cohort /shared/experiment/prepared \
  --cohort groups.json --output /shared/experiment/cohort-01 \
  --timeout-seconds 18000
```

This starts only the policy and judge slots using derived stationary filesystem configs, cleans up its own processes, and leaves training inputs untouched. Use a fresh `--output` for each attempt and retain failed runs. See the [cohort guide](../../../../docs/cohort-yield.md) to author `groups.json`; nine-arm batch admission requires all nine arms and `required_batches > 0`.

## 3. Run bounded training (NCCL)

After cohort admission and required numerical checks pass, launch the eight-update NCCL run:

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" \
  python -m prime_rl.utils.run_prepared /shared/experiment/prepared \
  --timeout-seconds 21600
```

## What the evidence means

- **Cohort pass:** Confirms the authored stationary yield targets; batch formation requires `required_batches > 0`. It does not establish training or numerical parity.
- **Training pass:** Confirms execution, NCCL updates, and checkpointing (every 3 updates)—not learning quality (10-step warmup) or universal 8-GPU memory fit. Retain captured-rollout scoring, checkpoint/export audits, and evaluations before qualifying this configuration.
- **Timeouts:** Policy HTTP timeout is 15,600s (separate from the 300s terminal drain; shorter cohort deadlines lower the HTTP budget). Pad your job allocation beyond `--timeout-seconds` for verification, terminal cleanup, and checkpoint hashing. Service startup is included in the cohort command’s timeout.
