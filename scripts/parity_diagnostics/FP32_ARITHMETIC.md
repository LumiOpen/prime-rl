# FP32 arithmetic screen

`prime_rl.utils.fp32_arithmetic_probe.run_fp32_arithmetic_probe(layer, directory, linear_layer=q_proj)`
runs inside the native FP32 ROCm worker on an actual model attention layer. It
executes PyTorch FP32 GEMM and the installed `TritonAttentionImpl.forward`, with
fresh synthetic FP32 KV storage and the native metadata API. A dispatch witness
requires exactly one call to the frozen unified-attention entrypoint per case.
It does not change model parameters, math settings or the model's KV cache.

The worker must already select highest PyTorch FP32 precision without TF32 and
`TRITON_F32_DEFAULT=ieee`. The probe checks the reviewed backend/kernel source
hashes and records the installed compiler, native compiler binary and softmax
helper hashes. The caller must bind these to its actual runtime/container and
start with the declared fresh Triton cache; a matching version label alone is
insufficient. Run this while the worker is idle, before starting inference.

The directory must be new. It retains all synthetic inputs, FP64 references,
emulated controls and actual outputs in `tensors.safetensors`, plus metrics and
source/runtime identity in `report.json`. Use a sibling directory of the hidden
observer, such as `fp32-arithmetic-rank-N`, so the observer keeps its own fresh
output directory.

## Screen v2 and its scope

The versioned policy is `fp32-adversarial-arithmetic-v2`. Each actual result must
be finite and within **32 FP32 epsilon = 3.814697265625e-6 absolute error** of its
FP64 reference. Each associated emulated TF32 control must differ from that
reference by at least **64 times this bound**. The GEMM, QK-resolution and
PV-resolution cases must all pass. This is an arithmetic screen, not a replacement
for the existing full-model scientific parity limits.

The GEMM uses `64 × 1024` and `1024 × 64` operands to exercise a substantial
reduction dimension. Its dyadic products and partial sums remain exactly
representable in FP32; the alternating-sign result is ±0.125. Emulated TF32
operand rounding removes the perturbation and returns zero. This probes the
selected PyTorch GEMM dispatch for that geometry, not every model projection.

Two additional cases use M=1 and M=4 rows from those same operands. They invoke
the live worker projection's `UnquantizedLinearMethod.apply` with private synthetic
FP32 weights and witness its dispatch to frozen `rocm_unquantized_gemm`. They retain
the native class, source hashes, shape, reference, control and actual output under
`native_linear_m1` and `native_linear_m4`. The bound and reduced-mantissa control
requirement are unchanged. This exercises the native decode-shaped linear route;
it does not mutate model weights or claim coverage of every projection geometry.

The deterministic cohort uses four causal query/key positions, grouped attention
heads and values near ±1. The QK case alternates `1 + 2^-12` and `1` in queries,
and ±1 in keys. For head sizes 16–128, every product and any dot-product partial
sum are exactly representable in FP32: they are multiples of `2^-12` with
magnitude below 129. The frozen kernel forms that dot product before multiplying
by the attention scale. There is no accumulation-rounding error in that specific
dot product. The remaining scale, four-element exponential/normalization and PV
operations have a well-conditioned absolute output scale; the 32-epsilon budget
is a conservative screen for their rounding and operation-order differences.
It does not assert a universal error theorem for GPU transcendental instructions.

The independent scalar reference for this case is `1`, `tanh(a)`,
`(2*exp(a)-exp(-a))/(2*exp(a)+exp(-a))`, `tanh(a)`, with
`a = head_size/2 * 2^-12 * scale`. The separate PV case has zero logits and values
alternating `1 + 2^-12` and `-1`; its outputs are `1 + 2^-12`, `2^-13`,
`(1 + 2*2^-12)/3`, `2^-13`. CPU tests check these closed forms independently of
the tensor reference.

Nearest-even rounding to a ten-bit mantissa removes the QK perturbation. Its
control deviation is at least about `4.88e-4` over the tested head sizes. The PV
control separately rounds the unnormalized exponential operand and values,
then divides by the unchanged row normalizer, matching the frozen kernel's
operation order for this single-tile cohort. Its maximum
separation is exactly `2^-12`, or 64 screening bounds. These are **emulated
operand-rounding controls**, not measurements of a GPU TF32 kernel. Passing does
not identify the compiler instruction sequence, exclude every compensated
reduced-precision algorithm, or establish full-model numerical parity.

The first draft used `2^-20`. CPU SDPA with head size 128 produced an error of
`2.0539924228679673e-6` on the QK case, so that draft failed. Its source, actual
CPU outputs and reproduction are retained separately. V2 permits expected FP32
operation-order differences while retaining a large margin against the explicit
controls. The revision predates any actual GPU execution of this probe. A failure
means **insufficient arithmetic evidence under this screen**, not proof that
TF32 caused the discrepancy. Independently review this argument and the actual
frozen operation order before using it for site acceptance.

CPU validation:

```bash
uv run python -m pytest --noconftest -q tests/unit/test_fp32_arithmetic_probe.py
```

These tests cover references and control sensitivity. The real worker entrypoint
rejects a CPU-only host. GPU/compiler arithmetic results remain pending until
that entrypoint has actually run in the selected runtime.
