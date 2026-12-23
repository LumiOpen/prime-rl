# Score the rollouts you already generated

Use a completed [cohort check](cohort-yield.md) to compare its actual sampled
probabilities with the native BF16 trainer. This reuses every original token,
mask and sampled probability, including zero-reward and filtered rollouts.
It does not generate replacement answers or require long prompts.

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" \
  python -m prime_rl.utils.captured_rollout_scoring \
  --request scoring.json --output scoring-attempt-01
```

Set `RUNTIME_PYTHON` to your provisioned runtime's interpreter, as for the cohort
check. This command uses that environment without installing packages.

Add `--prepare-only` to validate and seal inputs without starting GPU processes.
It exits `0` with `status: prepared` and writes `plan.json`; it does not write a
numerical `result.json`. Each invocation requires a fresh `--output` directory,
including actual scoring after a prepare-only check.
Preparation copies the parent checkpoint and tokenizer into the new attempt, so
allow disk space for one checkpoint. Run inside your existing ROCm allocation;
the command owns and cleans up only its trainer process group.

The request identifies:

| Field | Value |
| --- | --- |
| `schema_version`, `simulation` | `1`, `false` |
| `screen` | Completed cohort output directory |
| `observations` | Its native sampler observation journals, including terminal closure |
| `checkpoint`, `tokenizer` | Local immutable parent and tokenizer directories |
| `trainer`, `inference` | Native component TOMLs for the same BF16 recipe |
| `devices` | Allocated trainer device indexes, for example `[0, 1, 2, 3]` |
| `timeout_seconds` | Whole trainer execution budget; leave cleanup time in the job |
| `tolerance` | Original rollout tolerance JSON, or original smoke request containing `tolerances.rollout` |
| `comparator`, `comparator_sha256` | Existing Hub `qualification/prime_rl/parity/check.py` and its bare SHA256 |
| `runtime` | `trainer` and `sampler` provenance, each with `environment_manifest`, exact `producer_revision`, `site`, `container`, and `hardware` |

Environment/container hashes use `sha256:` prefixes. The runtime provenance has
the same shape as the native parity smoke request. Keep the original numerical
limits, minimum case/token coverage, and log-probability floor; this command
binds that policy to the retained cases and actual scoring runtime.

The diagnostic uses filesystem rollout transport and the complete native
single-run batch. Packing creates as many
micro-batches as needed, and every score is captured before its first optimizer
action. LR is zero and advantages are one for this diagnostic. Context length,
model arithmetic, optimizer/reduction dtypes and original masks are preserved.
This initial route supports single-turn text, temperature 1, unwarped sampling,
CP1/EP1 training, and TP1 sampler replicas.

## Reading the result

`result.json` contains the original checker's pooled, per-case and per-engine
metrics, failures, token deltas and policy identity. Exit `0` means those numeric
limits passed; exit `2` means they failed. Setup, incomplete evidence and trainer
errors exit nonzero and retain the attempt for inspection. A missing report is
never a pass.

Read `qualification` alongside `status`. Its `sampling_settings` and
`request_attribution` fields report independent evidence limits. Server-observed
sampling settings support stronger interpretation than a source reconstruction.
`qualification.client_sampling` and each case's `client_sampling_observation`
in `sampling-evidence.json` separately report whether client settings were
retained. A single call with absent client settings can be scored only when its
source-bound server receipt contains the complete resolved sampling controls,
raw log probabilities and an unwarped temperature-1 distribution. This does not
reconstruct or attest the absent client request. Retained client settings are
always cross-checked against the server receipt; source-derived conventions
require retained client settings.
Identical repeated outputs retain their multiplicity; ambiguous request
attribution is reported and limits conclusions about individual engines.

The attempt also retains normalized `trainer.json` and `sampler.json`, original
cohort evidence, native trainer logs/journals/token exports, and a separately
scoped tolerance file. These contain original model tokens and may contain
restricted dataset material; share only where the source data permits it.

## Captures without resolved sampling receipts

Keep them. Add `sampling_convention` to the request, pointing to a reviewed
source-reconstruction JSON with:

- `schema_version: 1`, `provenance: "derived_from_pinned_source"`, and `review_reference`.
- `native_source_sha256` matching `source.content_sha256` in the cohort's
  `inputs.json` (a bare SHA256, without the `sha256:` prefix).
- `sources`: source paths mapped to `{ "sha256": "…", "bytes": 123 }` pins.
- `logprobs_mode: "raw_logprobs"` and `parameters`: the pinned server sampling
  defaults, covering the fields in `sampling_evidence.SAMPLING_FIELDS`.

Review the captured server handler, dependency defaults, and retained client
sampling fields. The scorer overlays explicit client settings on these defaults
and checks the full-vocabulary, temperature-1 convention. Its
`qualification.sampling_settings` retains `derived_from_pinned_source`, including
when request attribution is ambiguous. It never relabels this as observed server
metadata. Do not rerun a useful captured population merely to add this
metadata.

This check covers a stationary parent and its captured outputs. It does not
replace reload/update smoke tests, verify original text rendering, or establish
learning stability after nonzero-LR updates.
