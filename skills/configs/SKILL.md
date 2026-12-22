---
name: configs
description: How the prime-rl config system works — TOML files, CLI overrides, composition, and special patterns. Use when creating configs, debugging config errors, or overriding values via CLI.
---

# Configs

prime-rl uses [`pydantic-config`](https://github.com/PrimeIntellect-ai/pydantic-config) — a Pydantic-based TOML + CLI config system (no tyro). Every entrypoint accepts TOML files via `@` and CLI overrides.

## Loading and composition

```bash
uv run rl @ examples/basic/reverse-text/rl.toml                                  # single TOML
uv run rl @ examples/basic/reverse-text/rl.toml --max-steps 50                   # CLI override
uv run rl @ base.toml @ overlay.toml                                       # left-to-right merge
uv run rl --model @ model.toml --data @ data.toml                          # nested section files
uv run rl @ base.toml --trainer @ trainer.toml --trainer.lr 1e-3           # mixed
```

Resolution order: CLI > config files (left-to-right) > class defaults. Merging is deep — unset fields in an overlay are preserved from the base.

Naming: CLI uses kebab-case (`--model.max-model-len`); TOML uses snake_case (`max_model_len`).

In `pre_batch_filters` and `post_batch_filters`, monitoring (`enforce=false`)
never blocks a later enforcing filter. The first enforcing hit drops the rollout
and stops further checks. Drop counts name the enforcing filter, never a monitor.
Detection flags are local to each pass: kept rollouts' pre-filter flags are reset
before the post-filter pass.

## Inspect & validate

```bash
uv run rl --help                                  # all fields and defaults
uv run rl @ rl.toml --dry-run --output-dir /tmp/x # write resolved TOML to /tmp/x/configs
```

For separately launched trainer/orchestrator configs with explicit transport,
validate and bind them without assembling an `RLConfig`:

```bash
uv run python -m prime_rl.utils.prepare_components \
  --trainer trainer.template.toml --orchestrator orchestrator.template.toml \
  --bindings /private/paths.json --output /private/new-preparation
```

The JSON maps complete `${NAME}` string leaves to values. Preparation preserves
native transport, writes authored and effective TOMLs, and refuses an existing
output directory. It reads no model/data inputs and starts no processes. Its
report covers configuration only; inference/judge endpoints, checkpoint/data
identities and the execution environment still need validation. Full-state
resume uses the native existing-run workflow, not this fresh-run preparer.

To author a separated trainer/policy layout, supply both inference and deployment:

```bash
uv run python -m prime_rl.utils.prepare_components \
  --trainer trainer.template.toml --orchestrator orchestrator.template.toml \
  --inference inference.template.toml --deployment deployment.toml \
  --bindings /private/paths.json --pin-parent --output /private/new-component-plan
```

The deployment file uses the native `MultiNodeDeploymentConfig` fields directly:

```toml
type = "multi_node"
num_train_nodes = 2
gpus_per_node = 8
num_infer_nodes = 1
num_infer_replicas = 1
orchestrator_on_inference = true
```

Author all six fields explicitly. Positive trainer-node/GPU counts, including odd
counts, are supported at the configuration boundary. `gpus_per_node` determines
trainer ranks and the homogeneous per-node reservation; it never changes policy
TP/DP. The generated task map assigns trainer nodes first and one policy node
with the CPU orchestrator last. This is a logical plan, not observed placement.
Other deployment fields are rejected; `nodes_per_fsdp_group` may only be `None`.

This route validates each component with its own native type, without combined
RL auto-setup. It requires CP1/EP1, `trainer.model.dp_replicate=1`, a matching
`orchestrator.num_train_workers`, and one TP1/DP1 request-drain policy
API using filesystem weights. Bind the orchestrator's direct `/v1` HTTP endpoint
to loopback at the inference port, and give its client and inference the same
request-drain timeout. Native client validation rejects multiple endpoints,
elastic discovery and routers; a separate admin URL must address the same direct
endpoint. The policy URL must contain no whitespace/controls and use exactly the
`/v1` path. Author `inference.model.max_model_len` as an integer at least as large
as `orchestrator.seq_len`; preparation never infers it from the model or hardware.
Both trainer and orchestrator need fresh checkpoint settings and matching positive
`max_steps`; enable trainer token export. Resume,
including `-1`, FSDP auto-setup, judge/teacher services and component environment
overrides of runtime/scheduler/observation ownership are unsupported.
Loader paths (`LD_PRELOAD`, `LD_LIBRARY_PATH`) and torchrun identity variables
belong to the site runtime, not component environments. Duplicated native fields
in `vllm_extra` must match both value and type. `logprobs_mode` belongs to
`vllm_extra`, so an authored `raw_logprobs` selection remains supported.

The resolver reuses native trainer/orchestrator checkpoint, output and W&B
pairing checks; it checks equal step/sequence horizons, filesystem transport and
the same parent/tokenizer across all components. It also retains the combined
FP32 trainer/preserved-HF sampler pairing rule. That option's model-family and
numerical runtime restrictions still require native model/runtime validation;
configuration preparation does not inspect the parent architecture. Combined
Slurm submission, GPU-derived inference parallelism and FSDP auto-setup are not
run. Judge detection covers native frozen-model references and recognized judge
fields; arbitrary environment code/arguments still need separate dependency
inspection before execution. Configuration validation is not proof that an
environment has no undeclared external services.

For explicit native BF16, put matching `[native_bf16]` tables in the standalone
trainer and inference TOMLs, using the ops-generated exact role/provider pins.
Supported architectures are ROCm gfx90a and gfx942. Capture each role's actual
runtime and target-built provider receipts, then regenerate the recipe when the
architecture changes. Runtime, provider and interface pins remain exact; source
support and CPU configuration checks do not establish GPU numerical qualification.
Both components must select it and `max_steps` must be at least two. The
standalone types retain all BF16 runtime restrictions; the combined `RLConfig`
multi-node BF16 guard is unchanged. A one-node four-rank trainer plus separated
policy uses `num_train_nodes=1`, `gpus_per_node=4` and `num_train_workers=4`;
keep batch, sequence horizon and scientific settings authored independently.
The policy task also reserves four GPUs but uses one. Neither configuration
validation nor single-node parity qualifies cross-host trainer collectives.
See [native BF16](../../docs/native_bf16.md) for runtime and completion contracts.

All components must name the same absolute local parent and its tokenizer.
`--pin-parent` requires a canonical model path and reads and hashes its full local
file inventory; bind the resolved path if the model directory is a symlink.
Omitting the flag
performs configuration validation without reading model files. Authored native
values must survive resolution, and the bundle retains exact submitted/effective
configs alongside the original template bytes. Bindings are retained as canonical
JSON. `handoff.json` is written last as the completion marker; retain an incomplete
directory after a write failure and choose a fresh output for retry. Relative
output paths, including `..`, are normalized before the bundle is written.

`component_plan.producer_context()` observes the native configuration source
hashes, Python version and package/serializer versions, including `tomli-w`.
Call it explicitly at the preparation or consumer boundary, then pass that trusted
context to `component_plan.decode_plan(handoff, files, directory,
expected_producer=context, require_parent=True)`. The decoder checks compatibility
before resolving configs and comparing submitted/effective bytes. It does not
discover the current producer environment or read model/data/output paths. Pins
cover the config package's Python source, not the full transitive execution
runtime. This is not launch-time verification of current assets.

The result is a schema-2 **configuration-only** handoff with
`execution_supported=true`: the native worker implements this fixed layout.
Execution requires `--pin-parent` and one existing homogeneous Slurm step with
one worker per node; see the [start-run skill](../training/start-run/SKILL.md).
The capability flag is not runtime, device, distributed numerical or completion
evidence. Keep native scientific settings unchanged when binding a site.

For a combined `rl` entrypoint, keep native science and site settings separate:

```bash
uv run python -m prime_rl.utils.prepare_rl \
  --config rl.template.toml --site site.toml \
  --bindings /private/paths.json --output /private/new-preparation
uv run rl @ /private/new-preparation/rl.toml
```

Bindings are for string/path fields; write numbers and booleans as native TOML
values. The site file uses native deployment, server/parallelism and per-role environment
fields. It cannot supply learning rates, precision or other scientific choices,
and it cannot overwrite a value already present in the science file. Preparation
rejects explicit fields changed by native auto-setup, such as a conflicting
component transport or inference DP count. Use the shared native field when it
owns that setting, or omit the conflicting value to accept the recorded default.

Site environment variables can change numerical behavior and belong in runtime
qualification. Declare `[inference]` in science to use managed inference; site
settings cannot enable it implicitly.

Inspect `rl.effective.toml` and `handoff.json` before launch. `handoff.json` is
the completion marker; a failed write may leave an incomplete private directory.
Choose a new output on retry and retain the failed directory. Prepared paths are
absolute, so the bundle is not relocatable. Preparation writes no
model state, verifies no runtime assets and starts no processes. It requires a
fresh output and rejects resume/cleanup settings; native recovery remains a
separate existing-run operation. The final command runs inside the selected
site environment/allocation and has the native launcher's normal behavior.

## Observing an ordinary RL weight update

Set `PRIME_RL_OBSERVATION_DIR` to a fresh private directory and
`PRIME_RL_OBSERVATION_ID` to one fresh UUID shared by the launcher and all
component environments to record filesystem weight loads, request-level
worker generations, serialized batches and trainer token identities. Enable
`trainer.enable_token_export = true`. `PRIME_RL_OBSERVATION_REQUIRED=1` makes an
observation failure stop the run; without it, failures warn and leave the audit
incomplete. Observation is off when the directory variable is absent.

Use this only for a bounded, single-run, local-safetensors, nonstreaming text
smoke with filesystem transport, DP1/PP1 inference and no LoRA, speculation or
KV transfer. It hashes all checkpoint shards and samples 17 values per parameter.
Initial hashing happens inside the first worker RPC and blocks the engine;
reloads rehash before and after loading. Retain the complete pinned source/runtime manifest,
all process journals, native component configs, token exports and traces.
Do not set the isolated `PRIME_RL_PARITY_*` variables for a real update: that
separate capture requires zero learning rate and fixed checkpoints.

After the processes exit:

```bash
uv run python -m prime_rl.utils.rl_observation /private/observations
```

Verification uses the same `PRIME_RL_OBSERVATION_ID`; for offline collection,
pass `--observation-id <uuid-from-launch>`. Mixed or unexpected identities fail.

The verifier matches actual sent/received batches and trainer token exports to
requests whose worker load generations stayed unchanged. It binds changed
worker samples to this run's observed trainer broadcast by checkpoint path and
full source-byte identity. Missing, duplicate or ambiguous joins fail explicitly.
All-false masks are recorded without stopping capture, but unsupported shipped
samples fail verification. Each contiguous sampled span must match a complete
sampler response, including its exact preceding prompt tokens and FP32 sampling
logprobs. This covers renderer multi-turn branches whose earlier completions
remain context for later turns. Missing spans, altered masks or prompt prefixes,
and ambiguous worker generations fail. Masking an arbitrary subset of a single
response is not supported. Adjacent responses require separating context tokens;
otherwise their mask spans merge and fail the complete-response match. Use a
nonempty environment name when samples end in masked context, so the exporter
can distinguish that context from padding.

The native trainer records sample preparation before packing, checking that its
tokens, mask and sampling logprobs are the exact prefix selected by `seq_len`.
Truncated trainer exports require this evidence; an unexplained partial export
fails. The exporter splits packed sequences and removes only actual padding.
Batch steps must match the run-specific token-export steps. These checks observe
the authored truncation behavior; they do not choose a different context limit.

Success means `observed_sampler_to_trainer_token_flow` for the retained prefix.
Token export follows backward but precedes the optimizer step. The observer
does not verify completed optimizer steps, whole-run completion, KV-cache
correctness, numerical parity or model quality. Retain native process exits,
update counters, checkpoints and evaluation separately. Group-start labels and
three finished updates alone do not prove that reloaded samples reached training.
Unchanged parameter samples are inconclusive, not proof of unchanged weights.


## Validators

Incompatible combinations (e.g. CP requires flash attention) must raise in a `model_validator` at resolve time, not at runtime. When renaming a field, emit a deprecation warning with a migration hint — never silently drop.

## Special syntax

**Booleans** — CLI `--flag` / `--no-flag`; TOML must be explicit (`enforce_eager = true`).

**None** — TOML has no null, use the string `"None"` (`max_model_len = "None"`); CLI: `--model.max-model-len None`.

**Lists** — TOML uses array of tables; later config files replace lists wholesale, so overlays must include the full desired list:

```toml
[[orchestrator.train.env]]
name = "reverse-text"
taskset = { id = "reverse-text-v1" }
harness = { id = "null", runtime = { type = "subprocess" } }
```

CLI: `--orchestrator.train.env.0.taskset.id reverse-text-v1`.

**Dicts** — TOML uses a section; CLI takes a JSON string: `--vllm-extra '{"key1": "value1"}'`. This works for plain `dict` fields only — nested pydantic-model fields (e.g. `algo`) reject JSON strings; use dotted keys (`--orchestrator.algo.type max_rl`) or a TOML overlay file.

**Discriminated unions** — set the `type` field to pick the variant (`[orchestrator.algo] type = "max_rl"`). Omit `type` to keep the default variant.

**Algorithms** — `[orchestrator.algo] type = "grpo" | "max_rl" | "opd" | "opsd" | "sft" | "echo"` — the type names the algorithm (credit assignment + loss routing, fused), and each type's class defaults are its vetted setting; any other key you set is your own assembly (e.g. `[orchestrator.algo.roles.user] alpha = 0.1` for echo — setting any echo role replaces the whole role table). There is no preset layer, and no config hook that points at user code — a new algorithm is a named class in the repo (subclass `Algorithm`, register it). Per-env override: `[orchestrator.train.env.algo] type = "opd"` (the env assembles its own algorithm). prime-rl only hosts the trainable policy; frozen models are inline external endpoints on the algorithm, named where the model is used — `[orchestrator.algo.teacher]` for opd (the frozen model scored against), `[orchestrator.algo.sampling.source]` for sft (the model it samples from), each with `name` + `base_url`. There is no shared `teacher` slot. opsd declares no model — it self-distills against the live policy. See `docs/algorithms.md`.

**Reference-KL controls** — `[trainer.ref_kl]` configures OPD/OPSD separately from
`[trainer.loss]`, which only configures the `rl` component. Defaults are `beta = 1.0`,
`mismatch_kl_coef = 0.001`, `probability_drop_threshold = 0.2`, and an uncapped
importance ratio. Set an optional threshold/cap to `"None"` to disable it. A ratio
cap truncates the policy-gradient weight; it does not zero gradients above the
cap. Teacher scoring needs one validated log probability for each requested token,
in the same order. Only an unscored first token may use a null/empty entry, which
becomes zero; BOS insertion and tokenizer compatibility must agree across servers.

**`BaseModel | None` fields** — bare flag enables defaults; nested override enables and sets:

```bash
--model.compile             # enables compile with defaults
--model.compile.fullgraph   # enables and sets fullgraph=true
```

In TOML, an empty section header (`[ckpt]`) does the same.

## Tokenizer identity

Native tokenizer setup preserves an existing padding token when saving training
exports. If no padding token exists, it uses the existing EOS token; missing both
is an error. Explicit chat-template overrides are still honored. Compare exported
special-token metadata with the identified parent during checkpoint validation.
Preserving PAD also preserves its special-token membership: the fallback renderer
strips registered special tokens from parsed response text. Native RL/SFT batch
padding and model-generation settings are separate from this tokenizer setup.

## Trainer LM-head precision

For a separate eager diagnostic using HF model operations in vLLM, set
`inference.preserve_hf_qwen3_ops = true`, `inference.model.enforce_eager = true`,
and `inference.vllm_extra.model_impl = "transformers"`. Keep
`inference.enable_hf_qwen3_rms_norm = false`. This bypasses the Transformers
backend's constructor-time norm/GLU/QKV fusion while retaining individual
parallel linears, vLLM attention and the configured head. It supports only
unquantized BF16/FP32 dense Qwen3, PP1, no LoRA/speculation and compilation mode NONE.
Defaults are unchanged. A tiny actual backend forward must precede a full-model
comparison; neither this option nor the plain Transformers backend implies HF
numerical equivalence. The observer records its exact singleton-batch row mapping.
Start every worker process with `USE_HUB_KERNELS=NO` before importing Transformers;
the diagnostic rejects enabled hub kernels and replaced norm/MLP forwards.
Use a standard loader (`auto`, `safetensors`, `pt`) or `dummy`.
Use Prime's inference server or the supplied probe, which install and verify the
worker patch. DP must be 1, and TP must divide both query and KV head counts.
Run `scripts/parity_diagnostics/hf_transformers_probe.py --output-dir <fresh-dir>
--tensor-parallel-size <tp>` at the intended TP before a full-model capture.

For an explicitly separate FP32 baseline, set trainer `model.compute_dtype="float32"`,
`model.attn="eager"`, `model.impl="hf"`, `model.compile="None"`, `model.ep=1`,
`matmul_precision="highest"` and `max_concurrent_runs=1`. Keep the already-compatible
FP32 optimization/reduction settings unchanged. This supports dense Qwen3, CP1,
no LoRA/quantization/VLM. Native inference exports and filesystem weight broadcasts use the
declared compute dtype, so FP32 updates survive a reload. Full-state checkpoints
retain their optimizer precision. BF16 remains the default.

Set sampler `model.dtype="float32"`, preserved HF operations and
`enable_fp32_lm_head=false` (the ordinary head is already FP32). Start workers with
`USE_HUB_KERNELS=NO`, `VLLM_FLOAT32_MATMUL_PRECISION=highest` and
`TRITON_F32_DEFAULT=ieee`; Torch's matmul setting alone does not constrain Triton.
The initial reference requires filesystem transfer and the pinned ROCm
`TRITON_ATTN` backend. Use a fresh `TRITON_CACHE_DIR` for each qualification
attempt and retain the actual worker/compiler settings. Run the probe above with
`--dtype float32`; it also captures the actual worker's GEMM and attention arithmetic
checks described in `scripts/parity_diagnostics/FP32_ARITHMETIC.md`. Eager trainer
attention uses dense quadratic masks and is a correctness baseline, not a
long-context performance recommendation. Qualify fixed inputs, cached decoding
and post-update reloads before accepting numerical agreement. CPU checks alone
do not qualify a GPU runtime or an asynchronous policy-version comparison.

For a controlled Qwen3 norm experiment, set
`inference.enable_hf_qwen3_rms_norm = true` and `inference.model.enforce_eager = true`.
This applies HF cast-before-gamma arithmetic to every sampler RMSNorm (including
Q/K), with BF16 residual addition. It supports unquantized BF16 dense
`Qwen3ForCausalLM`, without LoRA, speculative decoding, pipeline parallelism or
compilation. Use a standard loader (`auto`, `safetensors`, `pt`) or `dummy`.
Tensor parallelism is supported. It leaves checkpoint
epsilon, gamma weights and trainer settings unchanged. Defaults retain native
vLLM arithmetic. Requalify trainer/sampler parity on the exact runtime before
using this experimental setting for RL; CPU arithmetic checks are insufficient.

For an explicit precision experiment, set `trainer.model.enable_fp32_lm_head = true`.
It requires a positive fused-head token chunk size and an unquantized model without
logit softcapping. The head produces FP32 logits and accumulates gradients in FP32
before casting final gradients to their input dtypes. It does not change
`optimization_dtype` or `reduce_dtype`. CUDA/ROCm needs native
`torch.mm(..., out_dtype=torch.float32)` support; CPU tests use operand upcasting.
Unsupported GPU kernels fail. Set `trainer.matmul_precision = "highest"`; the
head rejects TF32/reduced FP32 policy without changing global settings. CUDA also
requires `torch.backends.cuda.matmul.allow_fp16_accumulation`,
`allow_fp16_reduced_precision_reduction` and
`allow_bf16_reduced_precision_reduction` to be false at process setup. ROCm uses
its native FP32 compute path. Backend policy is logged when installing the head.
GPU numerical qualification is still required for the exact runtime/container.
Sampler `inference.enable_fp32_lm_head` is a separate choice; qualify the exact
trainer/sampler pair after changing either setting.
The trainer consumes `ref_logprobs` supplied by the orchestration/teacher path;
this model flag does not change that separately configured reference scorer.
With tied embeddings, the final head gradient still combines with the embedding
gradient in the parameter dtype; this option changes only head computation.

The FP32 weight-gradient accumulator is limited to 8,192 vocabulary rows at a
time. Its accumulator and FP32 weight operand together need up to `8 * 8192 * H`
bytes for hidden width `H` (256 MiB at `H=4096`). The hidden-gradient accumulator
uses `4*N*H` bytes for `N` flattened microbatch tokens; the final BF16/FP16 cast
temporarily adds `2*N*H` bytes. At `H=4096` and `N=65536` these are 1 GiB and
512 MiB respectively. The final weight gradient still uses the parameter dtype.
Token-chunk intermediates and backend workspace add to these figures. FP32
backward GEMMs may substantially slow training; measure peak memory and step
time on the real model before scaling.

For a bounded parity diagnosis, the parity request can set
`"capture_hidden_vectors": true`. The default is false. This requires eager
sampler execution with compilation mode NONE, an uncompiled trainer, explicit token positions and a model
with `model.model.norm`. Every observed root forward writes CPU copies of the
final norm's input, optional residual and output beside the parity receipts.
The observer never replaces tensors or recomputes model values. Captures can be
large and synchronously copy from the device, so use this only for focused
probes. Before comparison, bind captured token IDs and positions to a unique
retained probe; rows precede the next-token shift. Hook-on/off equivalence must
be qualified on the actual GPU runtime. Captures alone do not qualify parity.
The controlled sampler runs one request at a time. Every worker acknowledges the
same journal forward-start receipt before generation; each capture snapshots that
context separately from its load identity. Trainer captures bind the receipt,
step and microstep. A capture without that required context fails immediately.
Keep repeated forwards and cache suffixes distinct when joining observations.
`source_layout` records each original tensor's shape, stride, contiguity, dtype
and device before copying. Saved tensors are contiguous CPU values; their layout
must not be used to infer the original layout or which kernel executed.


For attention diagnosis, also set `"capture_attention_layers": [0, 1]` in the
parity request. Only the fixed phase is observed. The sampler must use TP1 and
`TRITON_ATTN`; trainer attention must be FA2 with no dropout. Captures under each
hidden observer's `attention/` directory include projection inputs, actual
post-QK-normalization/RoPE Q/K/V, pre-output-projection attention output, and
referenced native cache blocks after their update. One active request is
supported, including chunked prefill and cached prefixes. Quantized KV, altered
multimodal masks, sinks and cascade attention are rejected.

Replay a capture inside the same frozen GPU runtime, with the original plan and
matching native journal:

```bash
uv run python -m prime_rl.utils.attention_replay observation.json \
  --plan plan.json --journal journals/fixed.sampler.sampler-0.jsonl \
  --output fresh-replay.json
```

Replay must reproduce the original native output exactly before it compares
FA2 and Triton on identical logical operands in that runtime. This is an explicit
kernel counterfactual, not the opposite engine's native dispatch or layout.
Optionally pass `--peer-observation` and `--peer-journal` to record both runtimes
and compare projection/QKV inputs, including the full consumed cached prefix.
Differences between runtimes and unjoined prefix provenance stay explicit. Failure is evidence that replay is
unqualified, not evidence of a kernel defect. Sampler replay retains original
strides and alignment modulo 256 while compacting referenced cache blocks;
trainer replay uses its original HF dense/varlen dispatch before an explicitly
constructed Triton layout. Cross-kernel trainer comparison currently requires
one complete unpadded sequence. The Python `compare_operands` helper compares
matched trainer/sampler projection inputs and Q/K/V separately, so differences
before attention remain visible. These diagnostics do not relax parity limits
or qualify a model for RL.

## RL trainer token exports

For rollout debugging, enable trainer-side token export with `trainer.enable_token_export = true` (or `--enable-token-export` when running the trainer entrypoint directly). It writes one JSONL record per exported sequence. Single-run/fallback exports go under `output_dir/token_exports/step_<step>/rank_<rank>.jsonl`; multi-run trainer exports with packer metadata go under the owning run directory, `output_dir/<run_id>/token_exports/step_<run_step>/rank_<rank>.jsonl`. Each record stores aligned per-token arrays for token ids, loss mask, component weight streams (rl/ce/ref_kl), advantages, entropy, mismatch KL, inference/trainer logprobs, importance ratios, probability deltas, and masking diagnostics. It does not decode token text in the trainer.

```toml
enable_token_export = true
```

Leave it unset for normal training. When enabled, it exports every sequence from each exporting rank.

## Key files

- `packages/prime-rl-configs/src/prime_rl/` — config classes under `configs/`; `utils/config.py` re-exports `BaseConfig` and `cli`
- `configs/debug/` — minimal debug configs
- `examples/` — full example configs

## Prepared schema-2 services

For colocated components, author native `type = "single_node"`, `gpus_per_node`,
`num_train_gpus` and `num_infer_gpus` in the deployment file. In this component
subset each inference GPU owns one TP1/DP1 policy replica. Add `num_rm_gpus`
only with `--judge`, equal to judge TP×DP. Counts must be positive integers and
fit the reservation. Slots are contiguous: trainer, policy replicas, judge.
Use loopback policy/judge endpoints, distinct HTTP/DP-RPC/NCCL ports and a
different trainer rendezvous port. Replica HTTP/DP-RPC ports use base + index.
The prepared plan records the exact slots; do not reduce ranks or replicas to
make a recipe fit. See [component preparation](../../docs/component-preparation.md).

`prepare_components` accepts an optional standalone `--judge` inference config
for `rubric-judge-env` custom rewards. A component-specific deployment adds
`policy_replicas_per_node`; `num_infer_replicas` remains the total independent
TP1/DP1 policy count. This extension is confined to component preparation and
does not change the combined `RLConfig` deployment contract. Use one explicit
orchestrator base URL per replica; colocated replicas use consecutive ports and
one assigned GPU each. Judge model/URL bindings must match all judge consumers.
For a bounded serving-concurrency experiment, author native
`max_num_seqs = 16` at the top level of the standalone judge TOML and pass it
with the existing `--judge` option. The field must be a positive integer; omission
preserves the vLLM default. `run3-services/nccl-services-test/judge-max16.toml`
provides this explicit TP1 profile with the original BF16, model/context and
reward settings. This bounds sequences per engine iteration, not dataset rows or
total requests. Judge `vllm_extra` overrides remain unsupported. Prepare a fresh
attempt and check effective engine arguments, startup, real responses and cleanup;
configuration validation does not prove memory fit or numerical equivalence.
For explicit two-device tensor parallelism, select the separate
`judge-tp2-max16.toml`. Only native `parallel.tp` changes from the max16 profile;
DP stays one. Reserve at least two GPUs for the judge and retain actual worker
rank/device observations. BF16 model dtype retains the enabled native FP32
output-head/router-logit defaults. This is a fresh parallelism experiment.
The read-only native `/worker_identity?nonce=HEX` route collects actual worker
rank/device facts using a fresh 32-hex nonce. Join these to owned process lifetimes
and the scheduler's assigned selectors; physical ordinal mappings are derived,
while unavailable GPU UUIDs remain null. No resident-weight proof is implied.
Full authoring and remaining supported-scope restrictions are in
[`run3-services`](../../configs/prelude/run3-services/README.md).

Schema-2 also accepts native NCCL with identical explicit native BF16 trainer
and sampler profiles, an unquantized trainer/orchestrator transfer contract and
`inference_world_size` equal to the owned policy endpoint count. Derive the
client transport from `orchestrator.weight_broadcast`; do not add a second knob.
Bind the same trainer-zero host and port in both components. Each TP1 engine
sees one GPU at local device zero and owns receiver rank `replica_index + 1`.
Use `run3-services/nccl-policy-test` for a model that fits one trainer device.
`run3-services/nccl-services-test` authors four trainer ranks, two isolated
policy engines and a TP1/DP1 judge with five updates for the bounded Prelude9B
candidate. It needs three distinct hosts assigned four devices each; unused
devices on the policy/judge hosts do not become trainer devices. The present
launcher rejects colocating trainer, policy and judge roles on the same host,
even when explicit disjoint devices would fit. Policy replicas may share their
policy host. These are separate qualification inputs: the services candidate
intentionally combines four-way trainer sharding and the judge, and success on
the small policy-only model does not qualify it. Preparation does not establish
full-model memory fit.
CPU preparation and stream tests do not qualify an actual GPU runtime.

Prepared checkpoint recovery uses `--recovery` with `--pin-parent`; see
[`checkpoint recovery`](../../docs/checkpoint-recovery.md). Keep both authored
`resume_step` values `None`; the pinned native control selects retained paths.
This route supports fixed trainer ranks/topology, ordinary AdamW without offload,
native BF16 NCCL, finite owned environments, optional owned frozen judge and no
evaluation. Use `configs/recovery/prelude-services` for the four-rank/two-policy/
one-judge topology, or the small-model example for a model that fits one trainer
device. Pass `--judge` for services. The optional recovery
`judge-tp2-max16.toml` explicitly selects TP2/DP1 and max16 before capture; keep
that selection and the combined native source/runtime fixed through restore.
The eight-update, interval-three recipe resumes step three with five updates
remaining. Step six is ineligible. Each trainer rank needs its own RNG and
checkpoint/restore receipts; judge bytes/config stay pinned across fresh service
lifetimes. CPU Gloo/DTensor proof does not qualify GPU FSDP/NCCL recovery. Match checkpoint intervals,
disable both retention policies and retain explicit environment source/data byte
inventories with caller coverage declarations. Recovery holds science, topology
and total horizon fixed and needs at least three remaining updates; five is
recommended for the lag gate. It discards in-flight work and does not reconstruct
missing optimizer history. A sealed failed source requires every stopped-task
lifecycle and successful cleanup before a fresh preparation is allowed.
