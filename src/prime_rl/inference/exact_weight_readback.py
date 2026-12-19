"""Worker-side exact readback for a paused request-drain transaction."""

import json
import os
import socket
from pathlib import Path

from prime_rl.utils.exact_weight_readback import compare_weights, require, validate_load_binding, weight_lock
from prime_rl.utils.matched_attention_rpc import plain_metadata


def _compare_worker(worker, expected, scope, artifact_kind):
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

    from prime_rl.inference.hf_transformers_ops import fp32_sampler_runtime
    from prime_rl.inference.request_consistency import worker_consistency_state

    with weight_lock(worker):
        parallel = worker.vllm_config.parallel_config
        require(
            parallel.tensor_parallel_size == parallel.data_parallel_size == parallel.pipeline_parallel_size == 1,
            "requires TP1/DP1/PP1",
        )
        before = worker_consistency_state(worker)
        physical = dict(worker.__dict__.setdefault("_prime_physical_load", {"generation": 0, "complete": True}))
        validate_load_binding(before, expected, physical, scope)
        worker.request_consistency_synchronize()
        runtime = fp32_sampler_runtime(worker)
        model = worker.model_runner.model
        padding = {}
        vocab = model.text_config.vocab_size
        for name in ("model.embed_tokens", "lm_head"):
            module = model.get_submodule(name)
            require(isinstance(module, VocabParallelEmbedding), "unsupported vocabulary module " + name)
            require(
                module.tp_size == 1 and module.num_embeddings == module.org_vocab_size == vocab,
                "added vocabulary or partitioned embedding",
            )
            size = module.padding_size
            require(type(size) is int and size > 0, "invalid native vocabulary padding")
            padded = ((vocab + size - 1) // size) * size
            require(
                module.org_vocab_size_padded == module.num_embeddings_padded == padded
                and module.num_embeddings_per_partition == padded,
                "vocabulary padding metadata differs",
            )
            padding[name + ".weight"] = padded - vocab
        tensors = model.state_dict(keep_vars=True)
        require(
            len({tensor.data_ptr() for tensor in tensors.values()}) == len(tensors), "aliased/tied weights unsupported"
        )
        result = {
            "status": "failed",
            "scope": scope,
            "before": before,
            "physical_load": physical,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "rank": worker.rank,
        }
        comparison = compare_weights(
            before["weight_dir"],
            tensors,
            scope=scope,
            padding=padding,
            artifact_kind=artifact_kind,
            model_config=model.text_config.to_dict(),
        )
        require(
            comparison["checkpoint"]["content_sha256"] == before["checkpoint_sha256"],
            "comparison selected a different checkpoint",
        )
        worker.request_consistency_synchronize()
        after = worker_consistency_state(worker)
        require(
            after == before and worker._prime_physical_load == physical,
            "physical load generation changed during readback",
        )
        require(
            {name: id(value) for name, value in model.state_dict(keep_vars=True).items()}
            == {name: id(value) for name, value in tensors.items()},
            "resident tensor population changed",
        )
        result.update(comparison, before=before, after=after, runtime=runtime)
        return result


def readback_worker(worker, expected, scope, output_dir, artifact_kind):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "failed",
        "scope": scope,
        "artifact_kind": artifact_kind,
        "expected": expected,
        "host": socket.gethostname(),
        "pid": os.getpid(),
    }
    try:
        result = plain_metadata(_compare_worker(worker, expected, scope, artifact_kind))
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        with (output / "report.json").open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    return result
