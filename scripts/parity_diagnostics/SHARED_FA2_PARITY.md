# All-layer shared-FA2 parity diagnostic

This native inference option changes the sampler's attention computation after
each acknowledged `parity_smoke` filesystem load. The trainer and sampler must
import the same explicitly pinned compiled FA2 provider. BF16 model compute,
the existing FP32 output head, trainer optimization/reduction dtypes, and authored
numerical tolerances stay unchanged. The option is absent by default.

In the inference TOML, alongside the existing eager preserved-HF dense Qwen3
configuration, select:

```toml
[shared_fa2_diagnostic]
provider_sha256 = "<64 lowercase hex characters for the compiled extension>"
interface_sha256 = "<64 lowercase hex characters for flash_attn_interface.py>"
```

The bounded scope requires `model.dtype="bfloat16"`, `model.enforce_eager=true`,
`preserve_hf_qwen3_ops=true`, `enable_fp32_lm_head=true`, TP/DP1, filesystem
asynchronous updates, and no prefix caching, LoRA, quantization or KV offload.
Set `vllm_extra.model_impl="transformers"`,
`vllm_extra.attention_backend="TRITON_ATTN"`,
`vllm_extra.enable_chunked_prefill=false`, and raw logprobs explicitly.
The trainer requires eager HF `flash_attention_2` and BF16 compute. Provider
hashes identify the actual loaded extension and Python interface on both sides.

For a separately selected matched BLAS diagnostic, add
`"diagnostic_blas_preference": "cublas"` and
`"diagnostic_sampler_linear": "torch"` to the ordinary parity request. This
native request option requires shared FA2 and is copied into both trainer and
sampler runtime profiles. It has no production configuration default. On ROCm,
the public PyTorch `cublas` preference selects the hipBLAS family; the actual
getter must change from `_BlasBackend.Cublaslt` to `_BlasBackend.Cublas`.
The second intervention sets `VLLM_ROCM_USE_SKINNY_GEMM=0` only in the owned
sampler child's copied environment before vLLM import and environment caching.
The plan records its inherited and selected values. The parent environment and
all other child variables remain inherited. Startup profiling therefore already
uses the skinny-disabled sampler setting, while BLAS preference activation still
follows the acknowledged load. This is a combined intervention, not BLAS-only
causal evidence.

The preference activates after the acknowledged physical model load in each
dedicated process. It remains active across sampler A/B/B reloads and throughout
each trainer phase, including backward, activation recomputation and the native
zero-learning-rate optimizer step. It does not change compute, optimization or
reduction dtypes, the existing FP32 head, provider, input cohort or thresholds.
Startup profiling before activation retains the ordinary BLAS preference. The process
is discarded on completion or failure; no preference-restoration claim is made.
Do not reuse these diagnostic processes for serving or ordinary training.

Use the ordinary entry point in an already authorized allocation:

```bash
uv run python -m prime_rl.utils.parity_smoke --request REQUEST.json --output NEW_DIRECTORY
```

Keep the reviewed request's fixed/reloaded/rollout phases, checkpoints, token
cases, sampling policy, tolerances and coverage requirements. Use a new output
directory. Reserve cleanup time under the existing
[supervision contract](SUPERVISION.md). A CPU `--prepare-only` run checks native
configuration and isolated snapshots; it cannot validate FA2 kernels.

Set `runtime.trainer.producer_revision` and `runtime.sampler.producer_revision`
to exact 40-character lowercase Git commits containing the executed source.
Record archive hashes and diagnostic labels separately. Request validation
checks this format before creating output directories or copying assets.

## Lifetime and receipts

Startup profiling uses the ordinary native backend. The diagnostic worker
installs instance wrappers on **every** decoder attention layer after the first
acknowledged physical load. Before each subsequent load it verifies and removes
its wrappers, runs the ordinary filesystem load, then installs fresh wrappers
and counters for that generation. The worker does not inherit the fixed-forward
diagnostic's single-load restriction. No dynamic fields are added to
`_prime_parity_state` or the return value of `parity_weight_state`.

`capture_hidden_vectors` remains supported. `capture_attention_layers` must be
empty: the operand observer also owns instance attention wrappers, and this
option rejects that combination instead of stacking ambiguous owners.

The native hash-chained sampler journal includes separate
`shared_fa2_worker_state_start`, `shared_fa2_worker_state_end`, and
`shared_fa2_request_coverage` events. They retain the immutable native load
digest, phase/generation, model/HF/head controls, actual provider and source pins,
wrapper ownership, and each layer's dense/varlen/token counters. Raw observations
are emitted before coverage validation so rejected observations remain visible.
Each trainer journal has a `shared_fa2_trainer_provider` event binding the
actual Transformers FA2 dispatch and compiled provider to its load receipt.

When the BLAS option is selected, every sampler start/end state additionally
contains `blas_preference`, joined to the immutable load, actual rank/PID and
native helper source. Each trainer rank emits `blas_preference_activated`,
`blas_preference_forward_start`, `blas_preference_forward_end`,
`blas_preference_optimizer_start` and `blas_preference_optimizer_complete`.
These bind actual getter values to the phase, native load acknowledgment and
active forward receipt. Rejected trainer observations are journaled before
validation; sampler observations are journaled before the controller validates
them. Missing or drifting preferences fail the diagnostic. Process shutdown
receipts do not prove OS semaphore cleanup.

Both roles require the actual `torch.cuda.tunable.is_enabled()` getter to be
false and retain its value plus BLAS/TunableOp environment variables at activation
and each observation. Trainer ranks are checked against the initialized process
group and journal PID. Sampler receipts retain actual skinny/AITER/tgemm/triton
flags, all projection-method coverage, Q apply and FP32-head source pins. Active
AITER paths are rejected; false and the pinned unsupported-platform `None`
results are distinguished from other values. The reviewed vLLM dispatch and
apply source hashes, with these bypasses disabled, establish the PyTorch linear
fallback for both prefill and q=1 decode. This does not identify the selected HIP
library algorithm. Those source pins deliberately reject another vLLM revision.
The retained head quant-method pin is inventory evidence; the unchanged FP32-head
`_get_logits` implementation calls `torch.mm` directly rather than that method.

Serial complete prefill requires one dense call per layer. A rollout of `N`
generated tokens requires that prefill plus `N-1` varlen calls, processing
`prompt_length+N-1` query tokens per layer. All layers must agree exactly.
`decode_exercised=false` means the request stopped after its first generated
token; it supplies no decode evidence and cannot satisfy a decode qualification.

## Interpretation

The kernel consumes gathered logical K/V from the native paged cache. It checks
current post-RoPE K/V, causal suffix positions, slot mapping, GQA geometry and
unsupported mask/quantization variants. The pinned ROCm CK implementation
ignores softcap, so nonzero softcap is rejected. Full singleton prefill uses
`flash_attn_func`; prefix/decode queries use `flash_attn_varlen_func`.

The gather and CPU metadata checks are deliberate diagnostic costs. A completed
`parity_smoke` run means capture completed; it is not a numerical pass or a
serving-performance result. Retain all raw sampler tokens/logprobs, trainer
exports, journals, process status, accepted and rejected cases, and the original
per-token comparisons. Apply the authored thresholds and coverage criteria
independently to fixed A, reloaded B and rollout B. Dense prefill agreement does
not establish q=1 varlen agreement with a full-sequence trainer reduction.
Likewise, a matching BLAS preference or exact prefix comparison does not establish
numerical correctness, an actual selected HIP kernel, arbitrary-training accuracy
or three-phase parity. The preference applies to all eligible GEMMs in each role,
including the existing FP32-head path; it does not isolate Q/O projections.

The [paged-backend investigation](SHARED_FA2_BACKENDS.md) describes a separate
serving candidate and the additional tests it needs.
