# Audit a checkpoint on CPU

Check that a completed training checkpoint has consistent AdamW state and that its
HF export matches the saved model. This reads local files; it needs no GPU,
scheduler, model download or running inference server.

Run after training has stopped, using immutable inputs and a new output directory:

```bash
uv run python scripts/parity_diagnostics/checkpoint_audit/audit_tensors.py \
  --checkpoint outputs/run/checkpoints/step_7/trainer \
  --export outputs/run/weights/step_7 \
  --config outputs/run/configs/rl.toml \
  --output audits/run-step-7
```

`report.json` contains the outcome, input hashes, runtime versions and counts.
`tensor-records.jsonl` contains each tensor's result. A failed audit returns a
nonzero exit code and retains available records. Existing output directories are
never overwritten.

The audit checks complete saved DCP chunk coverage, model and optimizer-moment
finiteness, optimizer counters, progress and scheduler state. It compares every
model tensor with its HF export, byte for byte at the configured export dtype,
including signed zero. `trainer.model.compute_dtype` selects both native compute
and export precision: absent or `bfloat16` checks the native BF16 cast; explicit
`float32` checks the original FP32 bytes. The auditor never infers precision from
the export or accepts a BF16 roundtrip as exact FP32. It hashes all input files and
loads one logical tensor at a time; allow memory for the largest tensor and its
exported/cast copies.

FP32 exports must also declare `float32` in their HF dtype metadata, without a
conflicting alias. The sampler must still request FP32 explicitly: vLLM's `auto`
policy can select reduced precision even with FP32 metadata.

Supported inputs are single-run AdamW checkpoints with the authored native cosine
schedule, including warmup, an untied HF model with FP32 optimization state, and a
stable BF16 or explicitly configured FP32 safetensors export at the configured
absolute final step. The scheduler state is replayed with the exact training
PyTorch runtime. A horizon inside warmup is supported; warmup equal to the horizon
is rejected because the native zero-duration decay fails at the final step.
Every saved model tensor must have optimizer state. LoRA, frozen saved tensors,
persistent buffers, renamed parameters, tied
embeddings and other dtype conversions are rejected. Unsupported formats need an
explicit audit implementation.

For a recovered run, supply the original `trainer.effective.toml` and add
`--recovery-manifest /path/to/prepared/recovery.json` to either command. The
manifest binds the declared starting step and unchanged trainer science. The
report verifies the source receipt counters and scheduler-state digest as
metadata; source artifacts, actual restoration and executed updates still need
the native recovery and completion evidence. Without a manifest or an authored
resume step, the starting step remains unknown. `expected_updates` is the absolute
saved optimizer counter. `updates_since_declared_initial_step` is arithmetic and
does not prove execution. Keep original effective defaults and explicit nulls;
do not substitute a sparse config or resolve new defaults.

A passing report verifies these saved artifacts. It does not establish successful
process cleanup, trainer/sampler numerical agreement, evaluation quality or release
eligibility; reports retain `UNQUALIFIED_DIAGNOSTIC` and disable descendant reuse.

For a faster counter-only readback:

```bash
uv run python scripts/parity_diagnostics/checkpoint_audit/inspect_optimizer.py \
  --checkpoint outputs/run/checkpoints/step_7/trainer \
  --config outputs/run/configs/rl.toml \
  --output audits/run-step-7-counters.json
```

Create the output parent first. This smaller check covers declared optimizer
counters, progress and scheduler values; use the full audit to check tensors and
model-to-optimizer coverage.

The tools require Python 3.12, PyTorch and safetensors. To use an existing CPU
Python environment without installing the full training stack, replace `uv run
python` with `uv run --no-project --python /path/to/python python`.

Run the CPU tests from the repository root:

```bash
uv run python -m pytest --noconftest scripts/parity_diagnostics/checkpoint_audit -q
```

Tests create tiny checkpoints, including an actual two-process Gloo/DTensor DCP
save, and check corruption, missing state, unsupported formats and failed reports.
