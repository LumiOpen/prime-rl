# Dense Qwen3 FP32 Reference

A slow, separately named numerical reference for dense Qwen3—not a 64k training configuration. It pairs an eager trainer with a preserved-HF vLLM `TRITON_ATTN` sampler while keeping the model, tokenizer, epsilon, and scientific thresholds unchanged.

## Configuration

Compose the `trainer.toml` and `inference.toml` overlays with your existing native configs and bind `${MODEL}`. A single trainer `compute_dtype` field controls both native compute and export precision.

Initial FP32 weight transfer supports **filesystem only**; NCCL transfer is currently excluded.

## Before Launch

- **All processes:** set `USE_HUB_KERNELS=NO` and use a fresh Triton cache for this experiment.
- **Sampler workers:** set `VLLM_FLOAT32_MATMUL_PRECISION=highest` and `TRITON_F32_DEFAULT=ieee`.

## Current Status

- **Unverified on GPU:** No GPU run of this candidate has completed yet. Passing CPU checks do not establish GPU precision or accuracy.
- **Baseline qualification:** Before treating this as a numerical baseline, collect worker-side IEEE arithmetic proof and verify post-update weight readback on GPU.
- **Prior results:** Existing BF16 failures remain valid and should be kept separate.
