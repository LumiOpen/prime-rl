# Selected block-zero boundary observations

Set `capture_hidden_vectors=true`, `capture_attention_layers=[]` and an explicit
`capture_block0_positions` list in a native parity request. Positions are logical
input-token positions, before the next-token shift. The default empty list
disables this extension. Native preparation validates the selection before
writing output or copying assets.

This diagnostic supports one sequence through the trainer's HF FA2 path and the
sampler's eager preserved-HF dense Qwen3 path. It observes the actual modules and
inherits the existing journal forward context and acknowledged load identity.
The sampler wraps the paged module's direct `forward` entry, separately from the
shared-FA2 adapter's implementation wrapper. The trainer observes the HF attention dispatcher and invokes its
original callable exactly once with unchanged arguments.

Each hidden-vector record includes selected rows at 19 boundaries:

- Input norm; Q/K/V projections; Q/K norms.
- Post-RoPE Q/K/V at the trainer HF dispatch or sampler paged-attention entry.
- O-projection input and output; post-attention norm input and output.
- MLP gate/up projections, activation, down-projection input and output.
- Final block output after its native residual addition.

O-projection input is the attention output actually consumed by that projection.
Post-attention norm input is the native attention residual sum. Down-projection
input is the native activation/up product. Final block output is the native MLP
residual sum. No observer recomputes any of those values.

`block0_*` tensors contain only selected rows with remaining dimensions flattened
in the evidence copy. `execution_context.block0` retains the selection, observed
order, original uncropped shapes/strides/dtypes, row axis, exact token IDs and
positions, module classes and forward-source hashes. Missing requested positions
remain absent; decode calls can legitimately contain zero selected rows.
Ambiguous repeated positions and incomplete boundaries reject the observation.
An exception retains the partial hidden record. Hooks are removed on close/reload,
and the trainer attention dispatcher is restored only when ownership still matches.

The two attention entry boundaries have different native layouts. They identify
post-RoPE operands at the named call sites, not final compiled-kernel arguments.
If attention output is the first differing boundary, capture full active Q/K/V and
the exact call context for a separate replay before assigning a kernel cause.

Compare full and shortened sequences under one checkpoint and one acknowledged
sampler generation, in both full/short/full and short/full/short orders. Preserve
exact common-prefix tokens/positions and require repeated identical-length calls
to agree. Start with a failing case and an unchanged control. A first difference
localizes an operation boundary; it does not establish why that operation differs.
Selected rows cannot establish whole-model parity or serving performance.
