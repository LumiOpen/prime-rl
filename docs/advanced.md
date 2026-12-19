# Advanced

This page covers the specialized features layered on top of the core training stack: our custom model implementations (with EP for MoE families and CP for long-context training), multimodal training, LoRA training, multi-tenant training, and disaggregated prefill/decode inference. For developer-side workflows (adding new model architectures, debugging modeling code at small scale), see [Development](development.md).

## Table of Contents

- [Custom Modeling](#custom-modeling)
  - [Expert Parallelism Backends](#expert-parallelism-backends)
- [Multimodal Training](#multimodal-training)
  - [Supported Families](#supported-families)
  - [Enabling VLM Mode](#enabling-vlm-mode)
  - [Limitations](#limitations)
- [LoRA Training](#lora-training)
- [Multi-Tenant Training](#multi-tenant-training)
- [Disaggregated Prefill/Decode Inference](#disaggregated-prefilldecode-inference)
- [Matched Attention Diagnostic Core](#matched-attention-diagnostic-core)

## Custom Modeling

`prime-rl` ships custom optimized model implementations for several MoE families. With `model.impl = "auto"` (default) the trainer picks the custom path when the HF config type is registered, falling back to plain HF otherwise. To force one:

```toml
[trainer.model]
impl = "custom"        # or "hf" to force the HF path
```

| Family | HF config types | EP | CP |
|---|---|---|---|
| GLM-5 / GLM-5.2 (`glm_moe_dsa`) | `zai-org/GLM-5`, `zai-org/GLM-5-FP8`, `zai-org/GLM-5.2`, `zai-org/GLM-5.2-FP8` | ✅ | ✅ |
| Qwen3 MoE | `Qwen/Qwen3-30B-A3B`, … | ✅ | ✅ |
| Qwen3.5 MoE | `Qwen/Qwen3.5-35B-A3B`, … | ✅ | ✅ |
| Qwen3 / Qwen3.5 VLMs | see [Multimodal training](#multimodal-training) | MoE only | ❌ |
| Laguna | `poolside/Laguna-XS.2` | ✅ | ✅ |
| MiniMax M2 | `MiniMax/MiniMax-M2` | ✅ | ✅ |
| Nemotron H | `nvidia/Nemotron-3-Nano-30B-A3B`, … | ✅ | ❌ |
| Trinity (AFMoE) | `arcee-ai/Trinity-Mini`, … | ✅ | ✅ |
| GLM-4 / GLM-4.5 / INTELLECT-3 | `THUDM/GLM-4-9B-0414`, `zai-org/GLM-4.5`, `PrimeIntellect/INTELLECT-3`, … | ✅ | ✅ |
| GPT-OSS (HF MoE) | `openai/gpt-oss-20b`, `openai/gpt-oss-120b` | ❌ | ✅ |

The custom path enables you to set EP, CP, selective activation checkpointing, low-precision training (`[trainer.model.quantization]`), and faster MoE kernels (`moe_use_grouped_mm = true`, default). Forcing `impl = "hf"` is mostly useful when debugging — it's slower and disables most MoE-specific knobs.

### Low-precision training

Set `[trainer.model.quantization]` to train dense linears and MoE expert GEMMs in low precision. Two backends are available via the `type` discriminator:

- `type = "fp8"` — DeepGEMM FP8 blockwise (requires SM90+ / Hopper). Options: `enable_grouped_gemm` (FP8 MoE expert GEMM). Both default on.
- `type = "mxfp8"` — torchao MXFP8 microscaling (requires SM100+ / Blackwell). Options: `enable_grouped_gemm`, `enable_a2a` (MXFP8 expert-parallel all-to-all), and `recipe` (`mxfp8_rceil` default or `mxfp8_rceil_wgrad_with_hp`).

```toml
[trainer.model.quantization]
type = "mxfp8"
recipe = "mxfp8_rceil"
enable_a2a = true
```

GLM-5.2 adds IndexShare: the DSA sparse-attention indexer runs only on a subset of layers and the remaining layers reuse the cached top-k indices. The trainer reads this schedule from the model's `indexer_types` config field and enables the index cache automatically, so no extra config is needed. To override the schedule manually, set `[trainer.model.index_cache]` (`topk_freq` or `topk_pattern`).

### Expert Parallelism Backends

`model.ep_comm_backend` picks the all-to-all kernel used for EP dispatch/combine:

- **`torch`** (default): TorchTitan's all-to-all collective. Works everywhere, no extra install.
- **`deepep`**: Utilizes DeepEP's custom all-to-all collectives. This provides better performance if EP dimension spans multiple nodes. We provide pre-built binaries for H100/H200 with cuda runtime 12.9 installed, you can install them by running `uv sync --all-extras`.
DeepEP requires some careful tuning to achieve optimal performance, tuning parameters are `deepep_num_sms` and `deepep_token_chunk_size`.

With DeepEP, gradient clipping is currently not supported. (`optim.max_norm` is set to `None` automatically.)

## Multimodal Training

### Supported Families

The built-in VLM registry covers:

| Family | `model_type` | Vision attr | LM attr |
|---|---|---|---|
| Qwen3.5 | `qwen3_5` | `model.visual` | `model.language_model` |
| Qwen3.5-MoE | `qwen3_5_moe` | `model.visual` | `model.language_model` |

### Enabling VLM Mode

Add `[model.vlm]` and bfloat16 dtypes:

```toml
[model]
name = "Qwen/Qwen3.5-4B"
impl = "custom"
optimization_dtype = "bfloat16"
reduce_dtype = "bfloat16"

[model.vlm]
vision_encoder_attr = "model.visual"
language_model_attr = "model.language_model"
# freeze_vision_encoder = true  # default; set false to fine-tune the encoder
```

The weight-broadcast key prefix is derived as `{language_model_attr}.layers.` automatically.

VLM training requires a registered custom PrimeRL implementation.

### Limitations

- **Vision encoder frozen by default.** The default LoRA targets do not match Qwen3.5 vision modules. Set `freeze_vision_encoder = false` to fine-tune the encoder; this is incompatible with LoRA because LoRA freezes all non-adapter parameters.
- **bfloat16 mandatory.** The trainer config validator refuses any other `optimization_dtype` / `reduce_dtype` for VLMs — vLLM serves VLMs in bfloat16 and a mismatch breaks the importance ratio.
- **Higher KL mismatch with multi-image inputs.** Expect noisier `mismatch_kl` than text-only; this is from minor numerical differences between the trainer's and vLLM's image processing.
- **Images aren't logged to monitors.** Sample logging captures the prompt text but not the actual images.

## LoRA Training

LoRA is enabled by adding `[model.lora]`:

```toml
[model.lora]
rank = 16
alpha = 32
dropout = 0.0
```

`target_modules` defaults to a reasonable cross-family set (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `experts`, plus a few latent-projection names for Nemotron). Unknown names are silently ignored, so the defaults work across architectures. Add architecture-specific names to extend coverage (e.g. `in_proj` / `out_proj` for Mamba).

LoRA is supported across SFT and RL. For RL, NCCL weight broadcast is **not** supported with LoRA — the default NCCL transport automatically falls back to filesystem when LoRA is enabled. To save the raw adapter alongside the merged HF weights:

```toml
[ckpt.weights]
save_adapter_separately = true
```

LoRA pairs naturally with [multi-tenant training](#multi-tenant-training) — each tenant gets its own adapter and the backbone is shared across all of them in trainer memory.

## Multi-Tenant Training

Multi-tenant training lets a single trainer + inference deployment serve many concurrent LoRA "tenants" — each a fully isolated run with its own orchestrator, LoRA adapter, optimizer, scheduler, checkpoints, and progress tracking — sharing the same backbone weights and the same vLLM server. This is the topology behind hosted training on the [Prime Intellect platform (Lab)](https://app.primeintellect.ai). The trainer-side implementation is the `MultiRunManager` singleton, enabled by setting `trainer.max_concurrent_runs > 1`. For the full API surface, see [`src/prime_rl/trainer/runs.py`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/src/prime_rl/trainer/runs.py).

## Disaggregated Prefill/Decode Inference

For large MoE serving, splitting prefill and decode onto separate vLLM groups can substantially improve throughput. Pick the prefill:decode ratio based on workload shape:

| Workload | P:D ratio | Why |
|---|---|---|
| Agentic (SWE, Lean) | 3:1 | Long growing contexts → prefill-heavy |
| Non-agentic (math, chat) | 1:2 | Short prompts, long generations → decode-heavy |

Example config: [`examples/advanced/glm-5.2/swe.toml`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/examples/advanced/glm-5.2/swe.toml) — full RL run on `GLM-5` with P/D disaggregation behind a `vllm-router`, FP8 inference, and NCCL weight broadcast, paired with an inference config from [`examples/advanced/glm-5.2/infer/`](https://github.com/PrimeIntellect-ai/prime-rl/tree/main/examples/advanced/glm-5.2/infer).

Monitor live queue depths to detect imbalance:

```bash
curl -s http://<prefill_node>:8100/metrics | grep num_requests_waiting
curl -s http://<decode_node>:8200/metrics | grep num_requests_waiting
```

If prefill queues and decode is idle, add prefill nodes (and vice versa).

**Required setup for disaggregated P/D (NIXL/UCX).** The pip-wheel NIXL's bundled UCX segfaults on the prefill→decode KV transfer (`signal 11: invalid permissions for mapped object` in `libucs.so`) — reproduced on vLLM 0.22 and 0.23, with/without mooncake, with/without llm-d. Building NIXL against UCX 1.19.x from source is therefore **required** (not optional) for disaggregated P/D.

```bash
salloc -N 1 --gres=gpu:1 bash -c 'bash scripts/install_nixl_from_source.sh'
uv pip install --reinstall --no-deps deps/nixl_cu12-*.whl
```

The script writes UCX 1.19 to `third_party/ucx/`; the bundled sbatch templates prepend it to `LD_LIBRARY_PATH` so it overrides the system version. Re-run both commands after every `uv sync`, since the lock pins the wheel.

## Matched Attention Diagnostic Core

For expert mismatch investigation—not normal training—an opt-in fixed-forward diagnostic compares trainer repeats (`T1`/`T2`) against one loaded sampler's native (`N1`/`N2`), shadow (`A1`/`A2`), layer-zero matched (`B1`/`B2`), and rollback (`A3`) passes across the four original cases, preserving FP32 optimization/reduction and BF16 compute.

The driver remains separate from ordinary parity capture. Start with the [request example](../examples/diagnostics/matched-attention-request.json), replacing its paths, source commit, plan hash, seed and allocated device IDs with those of a fresh enriched-observer parity capture. Clear `PRIME_RL_PARITY_PLAN`, `PRIME_RL_PARITY_OUTPUT`, and `PRIME_RL_PARITY_PHASE`, then run `prime_rl.utils.matched_attention_driver` (`prepare`, `run`, or `collect`; `trainer`/`sampler` are internal child modes) with a new output directory. Historical captures lack execution-context and decoder-layer-one fields, blocking attribution; leave them untouched.

CPU tests exercise the diagnostic contracts; native GPU dispatch remains unvalidated. `controls_stable` confirms repeatability only, `original_pipeline_interpretation_qualified` gates original-path attribution, and TensorWave full-model gates remain failed—none of this qualifies optimizers or ordinary RL.

## Request-Consistent Filesystem Reloads

Use this opt-in mode when a diagnostic requires each complete generation request
to use one physical weight generation:

```toml
[inference]
weight_update_consistency = "request_drain"
request_drain_timeout_s = 300
```

The RL entrypoint derives the orchestrator client protocol from this one setting
and selects filesystem broadcast when none is specified. Conflicting client or
broadcast settings fail validation. For separately launched components, explicitly
set the same mode on the server and `model.client.weight_update_consistency` in
the orchestrator. The client checks server mode and engine lifetime before use.

Requests remain concurrent. A reload closes admission, lets admitted requests
finish while the engine continues running, pauses the empty engine, loads the
checkpoint, validates every worker's completion, clears the prefix cache with an
acknowledgment, and resumes. `GET /consistent/status` reports the engine lifetime,
generation, active operation and any terminal failure. The client uses the atomic
`POST /consistent/reload` protocol; it never falls back to legacy pause/resume.

Initial support is one static inference replica and API frontend, DP1/PP1,
filesystem full weights from a local checkpoint, and unquantized dense Qwen2,
Qwen3, Llama, Mistral, Gemma or Gemma2 text models. Token generation must be
nonstreaming. LoRA, speculation, KV transfer/offload, elastic pools, chat
completion/evaluation and prefill scoring are rejected. Use a separate frozen
endpoint for evaluation. Other generating/admin routes and websocket requests
are blocked so they cannot bypass the request gate.

Keep the initial model directory immutable from engine construction onward and
each broadcast directory immutable for its entire load. Workers compare target
tensor keys/shapes with the initial checkpoint, hash the source files, synchronize
their device before acknowledging completion, and recheck the source bytes.
These receipts identify completed load operations; they are not full
tensor-equality measurements.
Every TP worker currently hashes the full shared checkpoint around validation
and loading, and the client hashes it too. This favors diagnostic verification
over reload throughput; its filesystem cost has not been measured. Preserve the
byte checks until any optimization is separately measured and reviewed.

If an admitted request exits without terminal engine output, or a load/cache
reset fails, the server closes admission permanently. Restart the **full engine**
from a known complete checkpoint with a new run identity; restarting only the API
frontend is rejected by worker ownership checks. A drain timeout before any engine
mutation returns `not_started`; the client fails that attempt without changing its
mode or replaying an ambiguous mutation.

The server durably records its first poison as `request_consistency_poisoned` with
engine, generation, operation-phase, and request metadata; schema validation can
poison the engine before any physical load starts. Both retained interval and
terminal verifiers reject poison even when no requests or loads began. Recorder
failure also poisons the engine, fails the operation, and reports
`poison_record_error` on `GET /consistent/status`; a missing record never proves
health. Treat `/consistent/status` as operational diagnosis only, not evidence
that admission closed; native terminal closure and acknowledgment are separately
required.

Choose environment/request deadlines that allow generation and the measured drain
and reload time. Ordinary rollout cancellation, timeout or shutdown can therefore
stop this diagnostic. The client reconciles a lost POST response in a separate
bounded read-only window, including a request not yet registered by the server;
it retains the engine/reload identity and never resends that mutation.

This mode adds drain-tail latency and changes batching, RNG scheduling and rollout
trajectories. The asynchronous default remains available. The mode appears in
resolved configs, request observation receipts and reload receipts. Per-request
consistency does not imply multi-turn consistency, numerical parity, successful
training or release eligibility. Preserve the independent numerical guards and
qualification evidence. CPU tests cover the native protocol with simulated
engines; physical GPU/cache behavior still needs validation in a separately
authorized GPU diagnostic. That diagnostic supplies the runtime evidence.
The runtime requires retained observation journals with
`PRIME_RL_OBSERVATION_DIR`, a fresh UUID in `PRIME_RL_OBSERVATION_ID`, and
`PRIME_RL_OBSERVATION_REQUIRED=1`. Config authoring and dry-run preparation remain
independent of those runtime variables. The final observer audit verifies the
initial engine binding, every physical load and cache acknowledgment, and every
started/completed request. Finish admitted requests before this final audit;
an actively generating prefix is not closed evidence. Keep the separate live
generation-crossing guard active during sampling. Never drop unfinished or failed
observations to make the final audit pass.
