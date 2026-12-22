# Native BF16 runtime

`trainer.native_bf16` and `inference.native_bf16` are an experimental opt-in for
ordinary RL. Both blocks must match; omission preserves the ordinary
default. The option uses the existing FA2 paged-KV gather adapter, process-lifetime
`cublas` preference and explicit sampler torch-linear selection. It does not
change optimizer, learning rate, loss, rewards, sampling, parent checkpoint,
BF16 compute, optimization/reduction dtypes or trainer head behavior.

The supported scope is dense HF Qwen3 on a pinned ROCm gfx90a or gfx942 runtime, eager
sampler TP/DP/PP1, preserved HF operations, the existing sampler FP32 head,
BF16 cache and no prefix caching, chunked prefill, quantization, LoRA or KV
offload/transfer. The trainer uses HF FA2 without compilation, CP1, ordinary
sampled data and token exports. Each prepared attempt uses a fresh output; the
bounded [checkpoint recovery](checkpoint-recovery.md) route can explicitly load
retained fixed-roster state into a new attempt, including each trainer rank's
RNG and an optional frozen judge identity. CPU proofs do not qualify GPU recovery.
Select `weight_update_consistency = "request_drain"` explicitly. An authored
async schedule is rejected; it is never converted silently.

## Ops-generated recipe

Experiment authors retain the scientific recipe and consume a reviewed ops
fragment containing matching `[trainer.native_bf16]` and
`[inference.native_bf16]` tables. The six fields are the provider and interface
SHA-256 hashes, separate trainer/sampler runtime profile hashes,
`blas_preference = "cublas"` and `sampler_linear = "torch"`.

Ops captures the actual `runtime_pin()` dictionary and compiled provider receipt
in each role's intended process environment, after that role's setup. Existing
audited diagnostic receipts can supply these exact dictionaries when the same
installed provider, sources, device and runtime controls will be used. Retain
the source journals and extraction provenance. Each input JSON file has exactly
`{"runtime": <runtime_pin dictionary>, "provider": <compiled provider receipt>}`.
Sampler runtime must include the explicit pre-import skinny disable (`"0"`).
Trainer and sampler profiles can differ and must not be copied across roles.

```bash
uv run python -m prime_rl.utils.native_bf16_recipe \
  --trainer-receipt trainer-runtime-provider.json \
  --sampler-receipt sampler-runtime-provider.json \
  --output native-bf16.toml
```

This CPU transformation retains input/output hashes in its printed receipt and
writes a new matched fragment. Profile hashes use canonical JSON SHA-256 without
a `sha256:` prefix. Review the source receipts before applying the fragment;
generation does not establish live runtime compatibility or numerical acceptance.
Every actual role rejects profile/provider/interface drift before native work.

Use the normal `prepare_rl` / `run_prepared` workflow with the resulting authored
configuration for combined single-node execution. Separated components use
`prepare_components` with standalone trainer, inference, orchestrator and native
deployment TOMLs, then the same `run_prepared` command on each owned task. Put the
identical `[native_bf16]` table in the standalone trainer and inference files.
The schema-2 resolver checks equality and at least two updates; completion retains
the selected options in `configured.native_bf16` and runs the same native receipt
join after the ordinary all-rank/task ownership and checkpoint joins.

For one four-GPU trainer node plus one policy/coordinator node, author
`num_train_nodes=1`, `gpus_per_node=4`, `num_infer_nodes=1`,
`num_infer_replicas=1`, `orchestrator_on_inference=true`, `type="multi_node"`
and `orchestrator.num_train_workers=4`. Both tasks receive four GPUs; policy uses
only its first assigned GPU. Its CPU coordinator uses the local loopback `/v1`
endpoint. This placement has no inter-host trainer collectives. Multiple trainer
nodes require separate distributed runtime and numerical acceptance. The combined
`RLConfig` BF16 path still requires a single-node deployment. Schema-2 refuses
teacher services, policy TP/DP greater than one, CP/EP greater than one and
multiple FSDP shard groups. Schema-2 services support fixed independent policy
replicas, a frozen rubric judge and explicit native NCCL transport; see the
[authored service recipes](../configs/prelude/run3-services/README.md).
Recovery requires a fixed rank/service roster, per-rank full-state evidence and
unchanged frozen judge bytes; its CPU proof does not qualify GPU recovery.

The standalone inference entrypoint applies native skinny disable before importing
the vLLM server, retaining the inherited value in the runtime-owned marker.
Do not author or inherit `PRIME_RL_NATIVE_BF16_*` process markers in schema-2
workers. Preserve the selected BLAS environment: actual process getters, exact
role runtime/provider profiles and per-load receipts still gate execution.

Keep mandatory ordinary observation, final full checkpoint and HF
export enabled, at least two steps and a schedule that samples after the first
reload. The horizon alone does not guarantee a post-reload sample. A complete native result requires generation-zero installation,
an acknowledged physical reload, a subsequent real request, paired all-rank
trainer forward/optimizer receipts and terminal adapter closure. A short run
without a post-reload request cannot satisfy that contract. The report remains
`qualification = "unassessed"`; numerical checks and export/evaluation acceptance
are separate. The FP32-specific resident-weight readback contract does not support
this BF16 mode.

## Lifetime and limits

Initial sampler installation happens while fenced before API readiness. Reload
closes owned wrappers, performs the existing filesystem load, reinstalls and
validates controls, then requires cache-reset acknowledgment before admission.
Failures poison the engine; restart the complete engine from a complete
checkpoint. Terminal close waits for requests and the fence before closing the
owned adapter. BLAS selection lasts through backward, recomputation, optimizer,
broadcast and final export; no process-exit restoration claim is made.

The gather adapter synchronizes CPU metadata and gathers GPU KV buffers. It has
no efficient-serving claim. Ordinary concurrent/mixed prefill-decode schedules
remain unqualified until checked using their actual shapes and schedule.

Both gfx90a and gfx942 use the same arithmetic and lifecycle code. Each requires
a provider built for the target architecture, exact role profiles and independent
numerical/runtime acceptance. Changing the architecture requires newly captured
role profiles and regenerated recipe pins; a gfx90a profile pin cannot validate a
gfx942 runtime. Source support alone does not establish numerical qualification,
and a binary or prior pass for one architecture is not evidence for the other.
Other architectures and non-ROCm runtimes are rejected.

Native controls have separate receipts linked to ordinary request/load receipts;
the ordinary worker snapshot schema and its strict verifier are unchanged. Trainer
receipts pin the load-time FA2 dispatch and bracket forward/optimizer boundaries;
they do not count actual trainer FA2 calls. Runtime/source hashing, module checks
at request boundaries and durable trainer observations add substantial overhead,
so timings in this mode do not establish normal serving or training performance.
A close timeout poisons API admission; cancellation of that await does not prove
the engine-side RPC has stopped. Dedicated-process teardown remains required.
