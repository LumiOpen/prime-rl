"""Tiny actual vLLM backend forward; start with USE_HUB_KERNELS=NO on an allocated GPU."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

import torch
import transformers
import vllm
from transformers import Qwen3Config, Qwen3ForCausalLM
from vllm import LLM, SamplingParams


def main():
    from prime_rl.inference.hf_transformers_ops import validate_hf_kernel_policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tensor-parallel-size", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args()
    validate_hf_kernel_policy()
    if not torch.cuda.is_available():
        raise RuntimeError("This probe requires an allocated CUDA/ROCm GPU")
    if args.dtype == "float32":
        cache_path = os.environ.get("TRITON_CACHE_DIR")
        if not cache_path:
            raise ValueError("FP32 probe requires a fresh TRITON_CACHE_DIR")
        cache = Path(cache_path)
        cache.mkdir(parents=True, exist_ok=True)
        if any(cache.iterdir()):
            raise ValueError("FP32 probe requires an empty TRITON_CACHE_DIR")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    model_dir = args.output_dir / "model"
    torch.manual_seed(9127)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).to(getattr(torch, args.dtype)).eval()
    model.save_pretrained(model_dir)
    del model
    llm = LLM(
        model=str(model_dir),
        skip_tokenizer_init=True,
        model_impl="transformers",
        dtype=args.dtype,
        enforce_eager=True,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=64,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        gpu_memory_utilization=0.2,
        kv_cache_memory_bytes=67108864,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        attention_backend="TRITON_ATTN",
        logprobs_mode="raw_logprobs",
        additional_config={"preserve_hf_qwen3_ops": True},
        worker_extension_cls="prime_rl.inference.vllm.worker.hf_transformers_probe.HFTransformersProbeWorker",
    )
    inventory = llm.collective_rpc("inspect_preserved_hf_operations", args=(str(args.output_dir / "hidden"),))
    outputs = llm.generate(
        [{"prompt_token_ids": [1, 13, 7, 6]}],
        SamplingParams(temperature=0, max_tokens=4, logprobs=1, prompt_logprobs=1, ignore_eos=True),
        use_tqdm=False,
    )
    closed = llm.collective_rpc("close_hf_probe_observer")
    completion = outputs[0].outputs[0]
    assert len(completion.token_ids) == 4
    assert all(
        torch.isfinite(torch.tensor(value.logprob)) for values in completion.logprobs for value in values.values()
    )
    observations = []
    for path in sorted((args.output_dir / "hidden").glob("rank-*/forward-*.json")):
        row = json.loads(path.read_text())
        assert row["forward_completed"] is True and row["capture_error"] is None
        assert row["row_layout"] == "outer_flat_tokens_inner_singleton_batch"
        assert row["identity"]["norm_class"] == "transformers.models.qwen3.modeling_qwen3.Qwen3RMSNorm"
        observations.append(
            {
                "file": str(path.relative_to(args.output_dir)),
                "tensor_sha256": row["tensor_sha256"],
                "input_shape": row["tensors"]["input_ids"]["shape"],
                "norm_shape": row["tensors"]["norm_output"]["shape"],
            }
        )
    from safetensors.torch import load_file

    expected_ids = [[1, 13, 7, 6]] + [[token] for token in completion.token_ids[:-1]]
    expected_positions = [[0, 1, 2, 3], [4], [5], [6]]
    ranks = {row["rank"] for row in inventory}
    assert ranks == set(range(args.tensor_parallel_size)), ranks
    for rank in ranks:
        paths = sorted((args.output_dir / "hidden" / f"rank-{rank}").glob("forward-*.json"))
        assert len(paths) == 4, (rank, len(paths))
        for path, ids, positions in zip(paths, expected_ids, expected_positions, strict=True):
            row = json.loads(path.read_text())
            tensors = load_file(path.with_suffix(".safetensors"))
            assert tensors["input_ids"].tolist() == [ids]
            assert tensors["positions"].tolist() == [positions]
            assert list(tensors["norm_output"].shape) == [1, len(ids), cfg.hidden_size]
            assert row["source_layout"]["input_ids"]["shape"] == [len(ids)]
    assert observations
    from prime_rl.inference import hf_transformers_ops
    from prime_rl.utils.hidden_observer import HiddenObserver

    result = {
        "schema": "prime-rl.hf-transformers-backend-probe.v1",
        "status": "passed",
        "simulation": True,
        "actual_gpu_execution": True,
        "synthetic_checkpoint": True,
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": args.dtype,
        "scope": "Synthetic two-layer checkpoint: backend startup, preserved HF modules, parallel linears, actual prefill/decode and observer row mapping. No full-model parity qualification.",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "vllm": vllm.__version__,
        "use_hub_kernels": os.environ["USE_HUB_KERNELS"],
        "device": torch.cuda.get_device_name(),
        "inventory": inventory,
        "observer_closed": closed,
        "generated_token_ids": list(completion.token_ids),
        "observations": observations,
        "sources": {
            "patch": hashlib.sha256(Path(hf_transformers_ops.__file__).read_bytes()).hexdigest(),
            "observer": hashlib.sha256(Path(inspect.getfile(HiddenObserver)).read_bytes()).hexdigest(),
        },
        "checkpoint_files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in model_dir.iterdir() if p.is_file()
        },
    }
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
