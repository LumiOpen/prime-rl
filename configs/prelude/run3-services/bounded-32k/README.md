# Bounded Prelude RL at 32K

This is an eight-update qualification recipe using Run 3d's nine reward arms,
32,768-token policy context and completion budget. It keeps the two no-think
judge arms' explicit 2,048-token cap. The single-node layout assigns four GPUs
to training, two to independent policy replicas and two to a frozen judge with
a 49,152-token context. These are candidate resource settings, not a memory-fit
or numerical qualification for every eight-GPU host.

Choose the policy parent explicitly. Starting from SFT v3 or an exported RL
checkpoint does not restore historical Run 2 optimizer state.
[PROVENANCE.json](PROVENANCE.json) records the bounded experiment's scope.

Use a provisioned native runtime with the selected source, dependencies and
qualified BF16 provider. The provider build and role-pinning instructions are in
the Hub's [BF16 operator guide](https://github.com/OpenEuroLLM/post-training-hub/blob/c339f85/integrations/prime-rl/OPERATOR_BF16.md).
Rebuilding for another architecture produces new provider/runtime pins. This
example does not build the site image or promise a portable `uv sync`.

Copy this directory, fill `bindings.example.json` as `paths.json`, and select
immutable local dataset subsets and reward resources. The bindings contain the
model, paths, runtime hashes, local endpoints and run tag; cluster allocation
and container selection stay outside the recipe. Before training, run the
[native environment preflight](../../../../docs/environment-preflight.md) and
choose cohort tasks and admission targets before inspecting generated rewards.

Set `RUNTIME_PYTHON` to the provisioned runtime's interpreter, then prepare once:

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" \
  python -m prime_rl.utils.prepare_components \
  --trainer trainer.toml --orchestrator orchestrator.toml \
  --inference inference.toml --judge judge.toml --deployment deployment.toml \
  --bindings paths.json --pin-parent --output /shared/experiment/prepared
```

On the assigned node, check rollout yield with fresh owned services:

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" \
  python -m prime_rl.utils.run_cohort /shared/experiment/prepared \
  --cohort groups.json --output /shared/experiment/cohort-01 \
  --timeout-seconds 18000
```

The [cohort guide](../../../../docs/cohort-yield.md) explains subset screens and
full-mixer targets. To establish nine-arm batch admission, author every arm and
set `required_batches` to a positive count; a selected-arm pass is insufficient.
The wrapper derives separate stationary filesystem-serving configs, starts the
prepared policy/judge slots, and stops only its owned processes. Training inputs
remain unchanged. Keep failed attempts and use a new cohort output for each run.

After admission and the required numerical checks, launch the prepared training
configuration in the allocation:

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" \
  python -m prime_rl.utils.run_prepared /shared/experiment/prepared \
  --timeout-seconds 21600
```

Training uses NCCL updates. Checkpoints are saved every three updates within an
eight-update horizon. The ten-step warmup intentionally extends past that bounded
horizon; this is not a learning-quality experiment. To test interruption and
restore, include `--recovery recovery-inputs.json` during the first preparation,
with source/data coverage for all nine arms, then follow the existing
[checkpoint recovery](../../../../docs/checkpoint-recovery.md) seal/prepare/run
workflow. Recovery inputs are actual local inventories, not guessed paths.

The policy HTTP deadline is explicitly 15,600 seconds, independently of the
300-second terminal drain budget. A shorter cohort deadline lowers its HTTP
budget; it does not change sampling caps. Allow extra allocation time for
service startup, draining, cleanup and checkpoint hashing. Completion proves
execution only; retain capture scoring, checkpoint/export audits and evaluation
results with the run before admitting it as a reusable qualified configuration.
