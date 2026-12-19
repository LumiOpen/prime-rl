# Compare the sampler's complete loaded weights

The FP32 diagnostic can compare every loaded Qwen3 weight with its safetensors
source. Enable it in the inference process environment:

```toml
[inference.env_vars]
PRIME_RL_EXACT_WEIGHT_READBACK_DIR = "/absolute/fresh/readbacks"
PRIME_RL_EXACT_RELOAD_ARTIFACT_KIND = "filesystem_broadcast"
```

Use the FP32 reference configuration, `request_drain`, TP1/DP1/PP1 and filesystem
safetensors broadcasts. The initial check runs before serving; every reload check
runs while admission is closed and the engine is paused. Failed checks poison the
reload and prevent generation from resuming. Existing required observation journals
link the full reports under `<directory>/<engine-id>/generation-<N>/report.json`.
`report_content_sha256` is the canonical JSON content digest, not the formatted
file's byte hash.

Generation zero permits an exact BF16-to-FP32 upcast of the released parent.
Post-update checks require original FP32 source tensors and FP32 resident bytes.
Broadcasts use their existing `STABLE` marker and the actual model's schema;
they do not need or invent an HF configuration file. An `hf_export` reload also
requires FP32 dtype metadata. The source kind and conversion are retained in each
report.

Comparison covers the complete independent dense-Qwen3 parameter schema, with
identical HF names and explicit TP1 vocabulary padding. Padding must contain
positive FP32 zero. Tied weights, biases, aliases, renamed/partitioned tensors,
nonfinite values and unsupported payloads fail. Nonpersistent derived buffers are
outside this checkpoint-weight comparison. Transfers use bounded chunks, with
per-tensor source and resident hashes, a second complete resident pass, immutable
source checks, and a physical-load lock and generation check around the operation.

For the final step, first verify training shutdown and pass the native checkpoint
audit. Then start a **fresh** diagnostic inference process with the audited export
as its model, a new observation UUID/directory, a new readback directory, and
`PRIME_RL_EXACT_RELOAD_ARTIFACT_KIND="hf_export"`. Use the existing
`RequestConsistencyClient` to initialize, explicitly reload that same export with
the final update number, and close the diagnostic engine. Retain generation 1's
`post_update_fp32` report and join its checkpoint identity to the auditor. Initial
loading alone is not this final reload check. Never reopen or append to the
training sampler's closed lifetime.

This proves equality to the selected source. The checkpoint auditor separately
proves that the source matches the saved training update. Numerical parity,
evaluation quality, process cleanup and release eligibility remain separate checks.

CPU checks:

```bash
uv run python -m pytest --noconftest -q tests/unit/test_exact_weight_readback.py \
  tests/unit/inference/test_request_consistency_integration.py
```
