# Exact Sampler Weight Readback

Verify that every weight loaded in the inference sampler matches its safetensors source. This diagnostic proves full weight equality to the selected checkpoint artifact—not numerical parity, evaluation quality, or release eligibility.

> **Status:** CPU tests are in place; real GPU evidence is pending.

## Verify a Final Checkpoint

Before running readback, confirm that training has shut down and that the exported checkpoint has passed the native checkpoint audit (which separately proves the export matches the saved training update).

Run the check in an allocated GPU environment with a fresh output directory:

```bash
uv run python scripts/parity_diagnostics/sampler_readback.py \
  --config fp32-inference.toml --export outputs/run/weights/step_7 \
  --step 7 --output readbacks/run-step-7 --timeout-seconds 900
```

This command launches and owns a fresh native engine lifetime—it never reopens the training sampler or requests rollouts. It initially loads the audited `--export`, then explicitly reloads that same export through the `request_drain` port, verifies every loaded weight, and shuts down cleanly.

* **On success:** `report.json` is written after clean shutdown with the effective config, generation-1 verification report, and reload/closure receipts.
* **On failure:** Partial artifacts (`operation.json`, `supervisor.json`, and worker reports) remain in `--output` for debugging.

## Scope and Requirements

* **Supported setup:** FP32 reference configuration, dense untied Qwen3, TP1/DP1/PP1, `request_drain`, and filesystem safetensors broadcasts (or `hf_export` with FP32 dtype metadata). Tied weights, biases, aliases, renamed or partitioned tensors, and nonfinite values fail verification.
* **Precision rules:** Generation 0 (initial load) permits an exact BF16-to-FP32 upcast of the base checkpoint. All post-update reloads require FP32 source tensors and FP32 resident weights. Initial loading alone does not count as the final reload check.

## Enable During Normal Inference

To run readback automatically on startup and on every reload during normal inference, set these environment variables. A combined RL config uses `[inference.env_vars]`; a standalone inference config uses `[env_vars]`:

```toml
[inference.env_vars]
PRIME_RL_EXACT_WEIGHT_READBACK_DIR = "/absolute/fresh/readbacks"
PRIME_RL_EXACT_RELOAD_ARTIFACT_KIND = "filesystem_broadcast"
```

The initial check runs before serving starts, and reload checks run while admission is closed and the engine is paused. Any failure poisons the reload and stops generation from resuming. Reports are written under `<directory>/<engine-id>/generation-<N>/report.json`.

## CPU Tests

```bash
uv run python -m pytest --noconftest -q tests/unit/test_exact_weight_readback.py \
  tests/unit/inference/test_request_consistency_integration.py
```