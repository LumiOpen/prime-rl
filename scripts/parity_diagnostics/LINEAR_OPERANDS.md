# Native linear operand diagnosis

`prime_rl.utils.linear_operand_probe.LinearOperandObserver` observes the actual
block-zero `q_proj` and `o_proj` unquantized linear calls. Install it only after
the ordinary worker acknowledges a fixed checkpoint/load generation. Supply the
native hidden observer so each full input/output and resident weight/bias is
bound to that forward's token IDs, logical positions and load receipt. Keep the
existing selected block-zero boundaries enabled and join them to the full rows.

The observer calls each original `quant_method.apply` unchanged. It temporarily
observes the actual Torch `F.linear` and enabled `tgemm.mm` endpoints; original
functions are called once and restored even on failure. Endpoint observations
identify the Python/C API path, not the selected HIP BLAS algorithm. Dispatch
flags alone cannot establish the executed endpoint. An unsupported/unobserved
path fails capture. No compute flags or mathematical operations are substituted.

Full original shapes, strides, dtypes, offsets and alignment are retained before
contiguous CPU copies. Resident weights are saved once per projection and checked
byte-for-byte on every subsequent forward. Full tensors remain separate from
the selected-row observer. Nonfinite values are never replaced with zeros.

After capture has completed, replay immutable operands on one allocated ROCm
device in the same pinned environment:

```bash
uv run --no-project --offline --python PYTHON python -B \
  scripts/parity_diagnostics/replay_linear_operands.py \
  --capture CAPTURE_DIRECTORY --output NEW_OUTPUT_DIRECTORY \
  --pair finnish-forward-0-full finnish-forward-1-short \
  --pair english-forward-0-full english-forward-1-short --repeats 3
```

The native-dispatch and direct BF16 `torch.nn.functional.linear` arms use the
actual full input, actual short input, and exact prefix of the full input. The
prefix arm holds retained row values fixed while changing the matrix row count.
Record whether its values equal the separately captured short input; do not
assume they do. Original captured layouts and pointer alignment classes must be
reconstructible. The original GPU addresses are not reproduced.

`--diagnostic-disable-bf16-reduction` adds a separately labeled native replay arm
with BF16 reduced-precision reduction disabled. The flag is restored in `finally`,
including failure paths; this is not a deployment or training change. FP16
reduction, model optimization/reduction dtypes and the existing FP32 head are not
modified. Retain raw outputs and comparisons from every arm and repeat.

For an explicitly authorized backend diagnostic after actual endpoint replay,
`replay_linear_blas.py` compares BF16 `F.linear` under the captured preference,
a labeled `preferred_blas_library("cublas")` preference (the hipBLAS-family name
on ROCm), and the restored baseline. It restores the exact getter enum in
`finally`, preserves all other controls, and records actual provider/runtime and
before/during/after preference receipts. It requires the observed Torch endpoint
and hipBLASLt-family baseline. Keep the original capture source and observer pins
unchanged when packaging this additive script. Library preference is not evidence
of an executed HIP library or algorithm; retain raw full/short/prefix outputs.

Use bounded native supervision for capture and replay. A completed replay is
not numerical equality, a BLAS-kernel diagnosis, performance qualification or
trainer/sampler acceptance. Independently verify request/load joins, full versus
selected rows, input/weight/source hashes, exact repeats and the resulting
operation-local differences before making causal claims.

The optional `ModelBlasDiagnosticWorker` supports a separate full-model fixed
scoring experiment after an operator intervention has been independently checked.
Its request-owned RPCs bind one physical B load to native, explicit hipBLAS
preference, and restored request blocks. They observe the effective selectors at
each eager forward and restore the exact saved enum after terminal completion.
Run only serial requests on an isolated engine; an unconfirmed submitted request
requires engine termination, not a rollback claim. Keep original source/capture
archives and prepare a new source/controller packet for this experiment.

This worker changes the process preference for all eligible BLAS calls during a
request, including possible algorithm selection for the existing FP32 head.
Model compute and head dtypes stay unchanged. Keep fixed-A scoring, changed-B
reload and cached rollouts as a separate qualification with the original limits.
