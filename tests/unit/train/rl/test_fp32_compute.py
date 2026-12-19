"""Actual CPU Qwen3 packing/gradients and weight transport; no GPU qualification."""

import importlib.util
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, distribute_tensor
from transformers import Qwen3Config, Qwen3ForCausalLM

from prime_rl.configs.trainer import ModelConfig, TrainerConfig
from prime_rl.trainer.weights import gather_weights_on_master, load_state_dict, save_state_dict
from prime_rl.utils.sequence import validate_eager_packed_positions

_spec = importlib.util.spec_from_file_location(
    "native_fp32_compute_head", Path(__file__).resolve().parents[4] / "src/prime_rl/trainer/models/layers/lm_head.py"
)
head = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(head)


@pytest.fixture(autouse=True)
def cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def fp32_config(**changes):
    return dict(compute_dtype="float32", attn="eager", impl="hf", compile=None, ep=1) | changes


def test_compute_defaults_and_explicit_reference():
    assert ModelConfig().compute_dtype == "bfloat16"
    actual = TrainerConfig(
        model=fp32_config(), matmul_precision="highest", max_concurrent_runs=1, enable_router_replay=False
    )
    assert actual.model.optimization_dtype == actual.model.reduce_dtype == actual.model.compute_dtype == "float32"


@pytest.mark.parametrize(
    "changes",
    [
        {"attn": "flash_attention_2"},
        {"attn": "sdpa"},
        {"impl": "auto"},
        {"compile": {}},
        {"cp": 2},
        {"ep": "auto"},
        {"lora": {}},
        {"optimization_dtype": "bfloat16"},
        {"reduce_dtype": "bfloat16"},
    ],
)
def test_rejects_unsupported_compute(changes):
    with pytest.raises(ValidationError):
        ModelConfig(**fp32_config(**changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"matmul_precision": "high"},
        {"max_concurrent_runs": 2},
        {"weight_broadcast": {"type": "nccl", "quantize_in_weight_transfer": True}},
    ],
)
def test_rejects_incompatible_execution(changes):
    with pytest.raises(ValidationError):
        TrainerConfig(
            **(
                dict(model=fp32_config(), matmul_precision="highest", max_concurrent_runs=1, enable_router_replay=False)
                | changes
            )
        )


def tiny_qwen():
    torch.manual_seed(341)
    cfg = Qwen3Config(
        vocab_size=67,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        pad_token_id=0,
        use_cache=False,
        attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    cfg._attn_implementation = "eager"
    return Qwen3ForCausalLM(cfg).float()


@pytest.mark.parametrize("fp32_head", [False, True])
@pytest.mark.parametrize("padding_reset", [False, True])
def test_packed_values_and_all_gradients_match_independent_documents(fp32_head, padding_reset):
    last_start = 0
    packed, separate = tiny_qwen(), tiny_qwen()
    head.inject_prime_lm_head(packed, chunk_size=3, fp32_output=fp32_head)
    head.inject_prime_lm_head(separate, chunk_size=3, fp32_output=fp32_head)
    # Includes a singleton, three real documents, and native-style reset-position padding.
    docs = [[1, 4, 8, 12], [7], [2], [19, 5, 31]]
    starts = [0, 0, 0, last_start]
    padding_start = 0 if padding_reset else last_start + len(docs[-1])
    positions = [list(range(start, start + len(doc))) for start, doc in zip(starts, docs, strict=True)]
    ids = torch.tensor([sum(docs, []) + [0, 0]])
    pos = torch.tensor([sum(positions, []) + [padding_start, padding_start + 1]])
    labels = torch.tensor([[4, 8, 12, 0, 0, 0, 5, 31, 0, 0, 0]])
    mask = torch.tensor([[True, False, True, False, False, False, True, True, False, False, False]])
    temp = torch.ones_like(ids, dtype=torch.float32)
    validate_eager_packed_positions(pos)
    result = packed(input_ids=ids, position_ids=pos, labels=labels, temperature=temp)
    loss = -(result["logprobs"] * mask).sum()
    loss.backward()
    offset = 0
    expected_loss = torch.zeros(())
    for doc, doc_positions in zip(docs, positions, strict=True):
        end = offset + len(doc)
        out = separate(
            input_ids=torch.tensor([doc]),
            position_ids=torch.tensor([doc_positions]),
            labels=labels[:, offset:end],
            temperature=temp[:, offset:end],
        )
        torch.testing.assert_close(result["logprobs"][:, offset:end], out["logprobs"], rtol=1e-6, atol=2e-6)
        expected_loss = expected_loss - (out["logprobs"] * mask[:, offset:end]).sum()
        offset = end
    expected_loss.backward()
    torch.testing.assert_close(loss, expected_loss, rtol=1e-6, atol=2e-6)
    for (name, actual), (expected_name, expected) in zip(
        packed.named_parameters(), separate.named_parameters(), strict=True
    ):
        assert name == expected_name
        assert actual.dtype == expected.dtype == torch.float32
        torch.testing.assert_close(actual.grad, expected.grad, rtol=2e-5, atol=2e-6, msg=name)
    # Changes in earlier documents and padding cannot leak into later real documents.
    changed = ids.clone()
    changed[:, :4] = torch.tensor([3, 22, 45, 16])
    changed[:, -2:] = torch.tensor([15, 27])
    other = packed(input_ids=changed, position_ids=pos, labels=labels, temperature=temp)
    torch.testing.assert_close(result["logprobs"][:, 4:9], other["logprobs"][:, 4:9], rtol=0, atol=0)


@pytest.fixture
def process_group(tmp_path):
    torch.distributed.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    yield
    torch.distributed.destroy_process_group()


@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_native_gather_export_and_reload_preserve_declared_precision(process_group, tmp_path, dtype, distributed):
    model = torch.nn.Linear(3, 2, bias=False)
    values = torch.tensor([[1.0001, 2.001, -0.33331], [0.00017, 4.009, 1.23457]])
    model.weight = torch.nn.Parameter(values.clone())
    model.register_buffer("counter", torch.tensor([3], dtype=torch.int64))
    correction = torch.tensor([1.0001, -0.33331], dtype=torch.float32)
    model.register_buffer("correction", correction.clone())
    if distributed:
        mesh = init_device_mesh("cpu", (1,))
        model.weight = torch.nn.Parameter(distribute_tensor(model.weight, mesh, [Replicate()]))
    initial = gather_weights_on_master(model, True, dtype=dtype)
    expected_dtype = dtype if distributed else torch.float32
    assert initial["weight"].dtype == expected_dtype
    torch.testing.assert_close(initial["weight"], values.to(expected_dtype), rtol=0, atol=0)
    assert initial["correction"].dtype == torch.float32
    assert torch.equal(initial["correction"].view(torch.int32), correction.view(torch.int32))
    assert initial["counter"].dtype == torch.int64
    with torch.no_grad():
        model.weight.add_(0.0001)
    state = gather_weights_on_master(model, True, dtype=dtype)
    save_state_dict(state, tmp_path, save_format="safetensors", save_sharded=False)
    reloaded = load_state_dict(tmp_path)
    torch.testing.assert_close(reloaded["weight"], (values + 0.0001).to(expected_dtype), rtol=0, atol=0)
    if dtype == torch.float32:
        assert torch.equal(reloaded["weight"].view(torch.int32), (values + 0.0001).view(torch.int32))
        assert not torch.equal(reloaded["weight"], reloaded["weight"].bfloat16().float())


@pytest.mark.parametrize(
    "changes",
    [
        {"enable_fp32_lm_head": True},
        {"model": {"dtype": "float32", "enforce_eager": False}},
        {"vllm_extra": {"attention_backend": "ROCM_ATTN"}},
        {"vllm_extra": {"attention_backend": "TRITON_ATTN", "kv_cache_dtype": "bfloat16"}},
    ],
)
def test_fp32_sampler_rejects_low_precision_or_incompatible_paths(changes):
    from prime_rl.configs.inference import InferenceConfig

    config = dict(
        preserve_hf_qwen3_ops=True,
        enable_fp32_lm_head=False,
        model={"dtype": "float32", "enforce_eager": True},
        vllm_extra={"attention_backend": "TRITON_ATTN", "model_impl": "transformers"},
    )
    assert InferenceConfig(**config).model.dtype == "float32"
    with pytest.raises(ValidationError):
        InferenceConfig(**(config | changes))


@pytest.mark.parametrize("inference", [None, {"model": {"dtype": "bfloat16"}}])
def test_combined_run_rejects_mismatched_sampler_precision(inference):
    from prime_rl.configs.rl import RLConfig

    trainer = dict(model=fp32_config(), matmul_precision="highest", max_concurrent_runs=1, enable_router_replay=False)
    with pytest.raises(ValidationError, match="float32 sampler"):
        RLConfig(
            trainer=trainer,
            orchestrator={},
            inference=inference,
            weight_broadcast={"type": "filesystem"},
        )


@pytest.mark.parametrize("positions", [[[11, 12]], [[0, 1, 11, 12]], [[0, 2]], [[0, -1]], [[0], [0]]])
def test_eager_rejects_boundaries_that_differ_from_fa2(positions):
    with pytest.raises(ValueError):
        validate_eager_packed_positions(torch.tensor(positions))


def test_eager_and_frozen_fa2_helpers_agree_on_singletons_and_padding():
    from transformers.masking_utils import find_packed_sequence_indices
    from transformers.modeling_flash_attention_utils import prepare_fa_kwargs_from_position_ids

    positions = torch.tensor([[0, 1, 0, 0, 0, 1, 2, 0, 1]])
    validate_eager_packed_positions(positions)
    segments = find_packed_sequence_indices(positions)[0]
    eager_starts = torch.cat(
        [torch.tensor([0]), (segments[1:] != segments[:-1]).nonzero().flatten() + 1, torch.tensor([positions.numel()])]
    )
    (cu_q, cu_k), _ = prepare_fa_kwargs_from_position_ids(positions)
    assert eager_starts.tolist() == cu_q.tolist() == cu_k.tolist()


def test_actual_checkpoint_wrapped_trainer_inventory_and_autocast_guard():
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    from prime_rl.inference.hf_transformers_ops import fp32_trainer_runtime, validate_fp32_forward

    model = tiny_qwen()
    head.inject_prime_lm_head(model, chunk_size=3, fp32_output=True)
    for index in range(len(model.model.layers)):
        model.model.layers[index] = checkpoint_wrapper(model.model.layers[index])
    model._prime_fp32_runtime = fp32_trainer_runtime(model)
    assert any("_checkpoint_wrapped_module" in name for name in model._prime_fp32_runtime["modules"])
    assert model._prime_fp32_runtime["rms_norm_eps"] == 1e-6
    positions = torch.tensor([[0, 1, 0, 0]])
    assert validate_fp32_forward(model, positions)
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(ValueError, match="autocast"):
        validate_fp32_forward(model, positions)
    model.model.layers[0]._checkpoint_wrapped_module.mlp = torch.nn.Identity()
    with pytest.raises(ValueError, match="expected HF Qwen3"):
        fp32_trainer_runtime(model)


def test_bf16_eager_models_do_not_activate_explicit_fp32_guard():
    from prime_rl.inference.hf_transformers_ops import validate_fp32_forward

    model = tiny_qwen().bfloat16()
    model.config.use_cache = True
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert validate_fp32_forward(model, torch.tensor([[12, 13]]), {"attention_mask": torch.ones(1, 2)}) is False


def test_fp32_combined_run_requires_explicit_filesystem_transport():
    from prime_rl.configs.rl import RLConfig

    trainer = dict(model=fp32_config(), matmul_precision="highest", max_concurrent_runs=1, enable_router_replay=False)
    inference = dict(
        preserve_hf_qwen3_ops=True,
        enable_fp32_lm_head=False,
        model={"dtype": "float32", "enforce_eager": True},
        vllm_extra={"attention_backend": "TRITON_ATTN", "model_impl": "transformers"},
    )
    with pytest.raises(ValidationError, match="filesystem"):
        RLConfig(trainer=trainer, orchestrator={}, inference=inference)
    actual = RLConfig(trainer=trainer, orchestrator={}, inference=inference, weight_broadcast={"type": "filesystem"})
    assert actual.trainer.model.compute_dtype == actual.inference.model.dtype == "float32"
    assert actual.trainer.weight_broadcast.type == "filesystem"


@pytest.mark.parametrize("mutation", ["parameter", "buffer", "attention"])
def test_trainer_inventory_rejects_lower_precision_or_other_attention(mutation):
    from prime_rl.inference.hf_transformers_ops import fp32_trainer_runtime

    model = tiny_qwen()
    if mutation == "parameter":
        model.model.embed_tokens.weight = torch.nn.Parameter(model.model.embed_tokens.weight.bfloat16())
    elif mutation == "buffer":
        model.register_buffer("unexpected_low_precision", torch.zeros(1, dtype=torch.bfloat16))
    else:
        model.config._attn_implementation = "sdpa"
    with pytest.raises(ValueError):
        fp32_trainer_runtime(model)


def test_actual_fsdp_policy_is_verified_on_cpu(process_group):
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    from prime_rl.inference.hf_transformers_ops import fp32_trainer_runtime

    model = tiny_qwen()
    fully_shard(
        model.model.layers[0],
        mesh=init_device_mesh("cpu", (1,)),
        mp_policy=MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32),
    )
    report = fp32_trainer_runtime(model)
    assert report["fsdp_policies"]["model.layers.0"]["param_dtype"] == "torch.float32"
    model.model.layers[0]._get_fsdp_state()._mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32
    )
    with pytest.raises(ValueError, match="FSDP compute"):
        fp32_trainer_runtime(model)
