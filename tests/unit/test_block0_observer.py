"""Native HF module hooks with a CPU attention boundary; no FA2/GPU qualification."""

import copy
import hashlib
import json

import pytest
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, Qwen3Config
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward

from prime_rl.utils.hidden_observer import HiddenObserver
from prime_rl.utils.parity_capture import block0_positions


@pytest.fixture
def native_model(monkeypatch):
    torch.manual_seed(910)
    config = Qwen3Config(
        vocab_size=31,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        attention_dropout=0.0,
        use_cache=False,
    )
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", eager_attention_forward)
    config._attn_implementation = "flash_attention_2"
    return model


def context():
    return {"forward_start_receipt": "sha256:" + "f" * 64, "checkpoint": "B", "generation": 7, "case_id": "synthetic"}


def read(root, index=1):
    record = json.loads((root / f"forward-{index:06d}.json").read_text())
    path = root / record["tensor_file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["tensor_sha256"]
    return record, load_file(path)


def test_selected_native_rows_preserve_outputs_gradients_and_rng(native_model, tmp_path):
    model = native_model
    ids, positions = torch.tensor([[1, 4, 9, 7]]), torch.tensor([[0, 1, 2, 3]])
    expected = model(ids, position_ids=positions).logits
    expected.float().square().sum().backward()
    gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    original = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]
    observer = HiddenObserver(
        model, tmp_path / "rows", {"scope": "synthetic CPU"}, require_context=True, block0_positions=[0, 2, 100]
    )
    observer.set_context(context())
    rng = torch.get_rng_state().clone()
    actual = model(ids, position_ids=positions).logits
    actual.float().square().sum().backward()
    assert torch.equal(expected, actual) and torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(parameter.grad, gradients[name]) for name, parameter in model.named_parameters())
    record, tensors = read(tmp_path / "rows")
    assert record["forward_completed"] is True and record["forward_context"] == context()
    metadata = record["execution_context"]["block0"]
    assert len(metadata["order"]) == len(observer.block0_observer.required) == 19
    assert all(value["positions"] == [0, 2] and value["input_ids"] == [1, 9] for value in metadata["rows"].values())
    assert metadata["rows"]["q_projection_output"]["source_layout"]["shape"] == [1, 4, 16]
    assert metadata["rows"]["attention_query"]["token_axis"] == 2
    assert torch.equal(tensors["block0_block_output"], tensors["decoder1_input"][0, [0, 2]])
    assert not torch.equal(tensors["block0_q_norm_output"], tensors["block0_attention_query"])
    observer.clear_context(context()["forward_start_receipt"])
    observer.close()
    assert ALL_ATTENTION_FUNCTIONS["flash_attention_2"] is original


def test_same_identity_full_short_full_preserves_selected_rows_and_uncropped_dimensions(native_model, tmp_path):
    observer = HiddenObserver(native_model, tmp_path / "order", {}, require_context=True, block0_positions=[0, 2])
    for length in (5, 3, 5, 3, 5, 3):
        observer.set_context(context())
        native_model(torch.arange(length).unsqueeze(0), position_ids=torch.arange(length).unsqueeze(0))
        observer.clear_context(context()["forward_start_receipt"])
    records = [read(tmp_path / "order", index) for index in range(1, 7)]
    for record, tensors in records:
        assert record["forward_completed"] and record["forward_context"] == context()
        assert record["execution_context"]["block0"]["rows"]["mlp_down_input"]["positions"] == [0, 2]
        assert tensors["block0_input_norm_output"].shape == (2, 16)
    assert [record["source_layout"]["block0_mlp_down_input"]["shape"][1] for record, _ in records] == [5, 3, 5, 3, 5, 3]
    assert torch.equal(records[0][1]["block0_block_output"], records[2][1]["block0_block_output"])
    observer.close()


class EntryBoundary(torch.nn.Module):
    def forward(self, query, key, value):
        return query


def test_sampler_entry_hooks_capture_post_rope_rows_without_replacing_dispatch(native_model, monkeypatch, tmp_path):
    model = native_model
    entry = EntryBoundary()
    model.attention_instances = {0: entry}
    attention = model.model.layers[0].self_attn
    attention.config = copy.copy(attention.config)
    attention.config._attn_implementation = "vllm"

    def sampler_dispatch(module, query, key, value, *args, **kwargs):
        flat = [tensor.transpose(1, 2).reshape(tensor.shape[2], -1) for tensor in (query, key, value)]
        entry.forward(*flat)
        return eager_attention_forward(module, query, key, value, *args, **kwargs)

    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "vllm", sampler_dispatch)
    ids, positions = torch.tensor([[1, 4, 9]]), torch.tensor([[0, 1, 2]])
    expected = model(ids, position_ids=positions).logits
    observer = HiddenObserver(
        model, tmp_path / "sampler", {}, sampler=True, require_context=True, block0_positions=[0, 2]
    )
    observer.set_context(context())
    assert torch.equal(model(ids, position_ids=positions).logits, expected)
    record, tensors = read(tmp_path / "sampler")
    assert record["forward_completed"]
    rows = record["execution_context"]["block0"]["rows"]
    assert rows["attention_query"]["token_axis"] == 0
    assert rows["attention_query"]["source_layout"]["shape"] == [3, 16]
    assert tensors["block0_attention_query"].shape == (2, 16)
    assert ALL_ATTENTION_FUNCTIONS["vllm"] is sampler_dispatch
    observer.close()
    assert not entry._forward_pre_hooks
    assert "forward" not in entry.__dict__


def test_missing_boundary_marks_returned_model_incomplete(native_model, tmp_path):
    observer = HiddenObserver(native_model, tmp_path / "missing", {}, require_context=True, block0_positions=[0])
    observer.block0_observer.handles[0].remove()
    observer.set_context(context())
    with pytest.raises(ValueError, match="omitted block-zero"):
        native_model(torch.tensor([[1, 2]]), position_ids=torch.tensor([[0, 1]]))
    record, _ = read(tmp_path / "missing")
    assert record["model_output_returned"] is True and record["forward_completed"] is False
    observer.close()


def test_unselected_decode_rows_remain_empty_and_position_joins_never_guess(native_model, tmp_path):
    observer = HiddenObserver(native_model, tmp_path / "decode", {}, require_context=True, block0_positions=[0, 2])
    observer.set_context(context())
    native_model(torch.tensor([[1]]), position_ids=torch.tensor([[5]]))
    record, tensors = read(tmp_path / "decode")
    assert record["forward_completed"]
    assert tensors["block0_attention_query"].shape == (0, 16)
    assert record["execution_context"]["block0"]["rows"]["attention_query"]["positions"] == []
    observer.clear_context(context()["forward_start_receipt"])
    observer.set_context(context())
    with pytest.raises(ValueError, match="unambiguous"):
        native_model(torch.tensor([[1, 2]]), position_ids=torch.tensor([[0, 0]]))
    assert read(tmp_path / "decode", 2)[0]["forward_completed"] is False
    observer.close()


@pytest.mark.parametrize("positions", [None, [True], [-1], [1, 1], "0"])
def test_invalid_selection_is_rejected(positions):
    with pytest.raises(ValueError, match="distinct nonnegative"):
        block0_positions({"capture_hidden_vectors": True, "capture_block0_positions": positions})


def test_selection_requires_hidden_identity_and_no_conflicting_operand_observer():
    assert block0_positions({}) == []
    assert block0_positions({"capture_hidden_vectors": True, "capture_block0_positions": [0, 1078]}) == [0, 1078]
    with pytest.raises(ValueError, match="requires capture_hidden"):
        block0_positions({"capture_block0_positions": [0]})
    with pytest.raises(ValueError, match="excludes"):
        block0_positions(
            {"capture_hidden_vectors": True, "capture_block0_positions": [0], "capture_attention_layers": [0]}
        )
