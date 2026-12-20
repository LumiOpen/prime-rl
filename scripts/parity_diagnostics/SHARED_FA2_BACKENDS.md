# Paged FA2 serving candidate on ROCm

There is no demonstrated drop-in vLLM backend that executes the pinned upstream
FA2 provider for all ordinary decoder operations in the inspected vLLM 0.26
source. This is a source assessment, not a benchmark or a GPU compatibility
result. Refresh the actual installed sources and provider pins before testing.

| Retained backend | Actual route | Same upstream compiled FA2 provider? |
| --- | --- | --- |
| `ROCM_ATTN` | Triton prefix prefill; custom/native or Triton paged decode | No |
| `TRITON_ATTN` | Triton unified attention | No |
| `ROCM_AITER_FA` | AITER FA varlen prefill; AITER Triton or paged decode branches | No; AITER is a distinct provider |
| `ROCM_AITER_UNIFIED_ATTN` | AITER Triton unified attention, with vLLM Triton branches | No |
| `FLASH_ATTN` | On ROCm `fa_utils` imports upstream `flash_attn_varlen_func`, but its backend passes the vLLM wrapper API | Incompatible public-call signature in the inspected source |

The last backend passes `out`, `seqused_k`, `scheduler_metadata`, `fa_version`,
descale, split and auxiliary-mask arguments. The pinned upstream function
instead requires cumulative `cu_seqlens_k` and returns its output. Merely
selecting `FLASH_ATTN` is not a complete integration.

## Upstream CK API evidence

Both `flash_attn_varlen_func(..., block_table=...)` and
`flash_attn_with_kvcache(..., block_table=..., cache_seqlens=...)` exist in the
pinned interface. Their CK entry points accept strided paged K/V with contiguous
last dimensions and require a page size divisible by **128**. The interface
docstring mentions 256 for the KV-cache API; 256 satisfies both contracts and is
the conservative initial backend block size. BF16, head dimensions divisible by
8 and at most 256, integer device metadata, and GQA divisibility are required.
Softcap is accepted but ignored by these CK implementations and must be rejected.

The numerical distinction is material: nonpaged varlen dispatches `fmha_fwd`,
while paged varlen dispatches `fmha_fwd_splitkv`. The KV-cache entry point also
uses split-KV even for `num_splits=1`, and can transpose q=1 grouped-query heads.
The same extension file therefore does **not** imply the same reduction or
rounding as the gathered diagnostic or a complete trainer sequence.

## Minimal explicit adapter proposal

Implement a native Prime-owned backend selected only by a separate explicit
configuration option. Reuse the native Triton metadata builder and cache update
contract (`forward_includes_kv_cache_update=False`), with an explicitly supported
256-token block size. Keep the existing BF16 Q/K/V and HF norm/RoPE/MLP/head
controls. Avoid a global monkey-patch of the `FLASH_ATTN` function.

1. View logical `(blocks, kv_heads, slots, 2*head_dim)` cache as K/V
   `(blocks, slots, kv_heads, head_dim)` using transpose and slice views. Preserve
   noncontiguous row/head strides. Do not materialize the context or repeat KV
   heads.
2. Build cumulative key lengths from existing device `seq_lens` using an int32
   device prefix sum. Reuse device `query_start_loc` and `block_table`; use the
   scheduler's existing CPU maximum lengths. Do not use `.item()`, `.tolist()`,
   `torch.equal` or device-to-host copies in the forward path.
3. Call upstream paged `flash_attn_varlen_func` with causal bottom-right masking,
   the exact softmax scale, zero dropout and softcap, then copy its BF16 result
   into the native output buffer. This one API can express mixed prefill/decode
   batches. A later dedicated KV-cache decode branch is another numerical gate.
4. Reject cascade, speculative queries, quantization, altered prefix masks,
   sinks/ALiBi and unsupported sliding-window variants until individually
   qualified. Validate static restrictions at construction and metadata build;
   retain provider pins in initialization receipts. No silent backend fallback.

This removes the diagnostic context gather and per-layer CPU synchronization,
but still requires timing and memory measurements. A numerical failure requires
kernel investigation; it does not authorize tolerance changes or full FP32.
If paged split-KV cannot meet the existing bound, a CK change preserving the
trainer's reduction while adding page addressing is a separate upstream kernel
project, not an established Python adapter remedy.

## Tests required before a serving claim

- CPU layout tests must prove K/V views alias the same storage under both native
  NHD/HND stride orders, retain GQA heads and correct block indices, and exclude
  unsupported shapes/dtypes/masks. Metadata tests cover mixed query lengths,
  page boundaries and exact suffix offsets without framework-wide mocks.
- A provider-pinned GPU microtest must compare paged calls with the gathered
  diagnostic for singleton full prefill, chunked suffix prefill, q=1 decode,
  mixed batches, GQA, shuffled physical pages and unused/NaN tail slots. Retain
  every elementwise difference, including rejected examples.
- Run all-layer fixed A, reload B and rollout B through ordinary native parity
  with unchanged tolerances. Compare every selected token against the actual
  trainer export, require decode coverage, and verify load/provider receipts.
- After numerical gates pass, profile forward calls to show no host metadata
  synchronization or full-context gather. Measure latency, throughput, peak
  memory and output stability over sequence length and batch size against the
  current native backend. Eager validity does not qualify graph capture.
