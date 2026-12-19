# FP32 reference configuration

Use these component overlays for a separately named numerical baseline with dense Qwen3. Bind `${MODEL}` to an immutable checkpoint, compose with the experiment's existing trainer/inference settings, and inspect the resolved configs before execution. They select ordinary native training and inference; no layer intervention is installed.

The trainer uses HF eager attention and FP32 compute. Inference uses the supported ROCm Triton backend with preserved HF operations and an ordinary FP32 output head. Keep the model, tokenizer, RMSNorm epsilon, optimizer/reduction precision and scientific acceptance limits unchanged. The declared trainer compute dtype also controls filesystem/NCCL weight broadcasts and inference checkpoint exports, preserving FP32 updates on reload.

Start every process with `USE_HUB_KERNELS=NO`. Sampler workers also require `VLLM_FLOAT32_MATMUL_PRECISION=highest` and `TRITON_F32_DEFAULT=ieee`. PyTorch's precision setting alone does not govern Triton attention. Record the actual worker settings and installed compiler source.

On the chosen allocation, first run the existing tiny backend probe with `--dtype float32`, then the native fixed/reloaded/rollout parity workflow. Include cached decoding and an actual post-update FP32 checkpoint. CPU tests cover packed values, gradients and loss masks, and exact native save/reload; they do not establish GPU numerical agreement. Retain the failed BF16 captures separately.

Eager attention allocates dense quadratic masks and attention matrices. This is a correctness baseline for bounded inputs, not a proposed 64k training configuration. Same-weight agreement also does not qualify comparisons between asynchronous policy versions.
