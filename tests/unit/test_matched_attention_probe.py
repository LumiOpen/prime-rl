"""CPU contract tests; fake kernels never qualify native GPU dispatch."""

import copy
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from prime_rl.utils import matched_attention_probe as probe
from prime_rl.utils.attention_observer import layout
from prime_rl.utils.matched_attention_probe import (
    assess_whole_forward_controls,
    compare_forward_repeats,
    prepare_fa2_arguments,
    run_layer_zero_probe,
)


@pytest.fixture
def call(tmp_path):
    size = 3
    q = torch.arange(size * 32 * 128).reshape(size, 32, 128).to(torch.bfloat16) / 128
    k = torch.arange(size * 8 * 128).reshape(size, 8, 128).to(torch.bfloat16) / 128
    v = k + 4
    projection = torch.ones(size, 4096, dtype=torch.bfloat16)
    cache = torch.cat((k, v), dim=-1).transpose(0, 1).unsqueeze(0).contiguous()
    tensors = {
        "query": q,
        "key": k,
        "value": v,
        "projection_input": projection,
        "input_ids": torch.tensor([4, 8, 9]),
        "positions": torch.arange(size),
        "kv_cache": cache,
        "block_table": torch.tensor([[0]], dtype=torch.int32),
        "compact_block_table": torch.tensor([[0]], dtype=torch.int32),
        "query_start_loc": torch.tensor([0, size], dtype=torch.int32),
        "seq_lens": torch.tensor([size], dtype=torch.int32),
        "slot_mapping": torch.arange(size),
    }
    trainer_values = {
        name: tensor.transpose(0, 1).unsqueeze(0).clone() for name, tensor in (("query", q), ("key", k), ("value", v))
    }
    trainer_values.update(
        projection_input=projection.unsqueeze(0).clone(),
        input_ids=tensors["input_ids"].unsqueeze(0).clone(),
        positions=tensors["positions"].unsqueeze(0).clone(),
        output=torch.ones(1, size, 32, 128, dtype=torch.bfloat16),
    )
    context = {"plan": "sha256:plan", "phase": "fixed", "checkpoint": "sha256:weights", "policy_version": 0}
    trainer = {
        "sampler": False,
        "layer": 0,
        "verified_case_id": "one",
        "forward_context": context,
        "runtime": {"simulation": True},
        "evidence": {"simulation": True, "plan": context["plan"]},
        "module_options": {"is_causal": True, "layer_idx": 0, "attn_implementation": "flash_attention_2"},
        "kwargs": {"dropout": 0.0, "scaling": 128**-0.5, "sliding_window": None, "use_cache": False},
        "layout": {name: layout(tensor) for name, tensor in trainer_values.items()},
    }
    event = {
        "sampler": True,
        "layer": 0,
        "verified_case_id": "one",
        "forward_context": copy.deepcopy(context),
        "runtime": {"simulation": True},
        "kernel_options": {
            "num_actual_tokens": size,
            "causal": True,
            "sliding_window": [-1, -1],
            "softcap": 0.0,
            "max_query_len": size,
            "max_seq_len": size,
            "scale": 128**-0.5,
            "cache_dtype": "auto",
        },
    }
    output = torch.empty(size, 128, 32, dtype=torch.bfloat16).transpose(1, 2)
    calls = []

    def native():
        calls.append("native")
        return output.fill_(2)

    def matched():
        calls.append("matched")
        return torch.ones_like(output)

    return {
        "arm": "matched",
        "reference": (trainer, trainer_values),
        "event": event,
        "tensors": tensors,
        "output": output,
        "native_call": native,
        "matched_call": matched,
        "directory": tmp_path / "probe",
        "repeat_id": "repeat-1",
        "cache_reset": {"repeat_id": "repeat-1", "acknowledged": True},
    }, calls


@pytest.mark.parametrize("arm,expected", [("shadow", 2), ("matched", 1)])
def test_separate_outputs_original_alias_and_noncontiguous_layout(call, arm, expected):
    arguments, calls = call
    arguments["arm"] = arm
    output = arguments["output"]
    before = layout(output)
    actual, receipt = run_layer_zero_probe(**arguments)
    assert actual is output and layout(actual) == before and (actual == expected).all()
    assert calls == ["native", "matched"]
    saved = load_file(str(arguments["directory"] / "tensors.safetensors"))
    assert (saved["triton_native"] == 2).all() and (saved["fa2_shadow"] == 1).all()
    assert (saved["consumed"] == expected).all()
    assert receipt["simulation"] and not receipt["native_callback_qualified"] and not receipt["whole_forward_completed"]
    output.zero_()
    assert (saved["triton_native"] == 2).all()  # retained evidence is not a live view


@pytest.mark.parametrize(
    "change",
    [
        "layer",
        "weights",
        "tokens",
        "query",
        "value",
        "cache",
        "positions",
        "chunk",
        "scale",
        "dtype",
        "reset",
        "plan",
        "unknown_kwarg",
        "unknown_tensor_kwarg",
        "unknown_sampler_option",
        "bad_cu_seqlens",
        "float_index_kwarg",
        "trainer_positions",
        "trainer_tokens",
        "output_dtype",
        "mask",
        "simulation",
    ],
)
def test_bad_scope_or_operand_fails_before_kernel(call, change):
    args, calls = call
    if change == "layer":
        args["event"]["layer"] = 1
    elif change == "weights":
        args["event"]["forward_context"]["checkpoint"] = "other"
    elif change == "tokens":
        args["tensors"]["input_ids"][0] += 1
    elif change in ("query", "value"):
        args["tensors"][change][0, 0, 0] += 1
    elif change == "cache":
        args["tensors"]["kv_cache"][0, 0, 0, 0] += 1
    elif change == "positions":
        args["tensors"]["positions"][0] = 1
    elif change == "chunk":
        args["event"]["kernel_options"]["max_seq_len"] = 4
    elif change == "scale":
        args["event"]["kernel_options"]["scale"] = 1
    elif change == "dtype":
        args["tensors"]["query"] = args["tensors"]["query"].float()
    elif change == "reset":
        args["cache_reset"]["repeat_id"] = "old"
    elif change == "plan":
        args["reference"][0]["evidence"]["plan"] = "old"
    elif change == "unknown_kwarg":
        args["reference"][0]["kwargs"]["new_option"] = True
    elif change == "unknown_tensor_kwarg":
        args["reference"][1]["kwarg_new_option"] = torch.ones(1)
    elif change == "unknown_sampler_option":
        args["event"]["kernel_options"]["sinks"] = True
    elif change == "bad_cu_seqlens":
        args["reference"][1]["kwarg_cu_seq_lens_q"] = torch.tensor([0, 1, 3])
    elif change == "float_index_kwarg":
        args["reference"][1]["kwarg_cu_seq_lens_q"] = torch.tensor([0.0, 3.0])
    elif change == "trainer_positions":
        args["reference"][1]["positions"] += 1
    elif change == "trainer_tokens":
        args["reference"][1]["input_ids"] = args["reference"][1]["input_ids"][:, :2]
    elif change == "output_dtype":
        args["reference"][1]["output"] = args["reference"][1]["output"].float()
        args["output"] = args["output"].float()
    elif change == "mask":
        args["reference"][1]["attention_mask"] = torch.ones(1, 3)
    elif change == "simulation":
        args["reference"][0]["evidence"]["simulation"] = False
    with pytest.raises(ValueError):
        run_layer_zero_probe(**args)
    assert calls == []
    assert json.loads((args["directory"] / "record.json").read_text())["status"] == "failed"


@pytest.mark.parametrize(
    "failure", ["wrong_shape", "wrong_dtype", "wrong_bytes", "nonfinite", "overwrite", "mutate_inputs", "interrupt"]
)
def test_callback_failure_never_records_consumed_success(call, failure):
    args, _ = call

    def matched():
        if failure == "wrong_shape":
            return torch.ones(3, 128, 32, dtype=torch.bfloat16)
        if failure == "wrong_dtype":
            return torch.ones_like(args["output"]).float()
        if failure == "wrong_bytes":
            return torch.full_like(args["output"], 3)
        if failure == "nonfinite":
            return torch.full_like(args["output"], float("nan"))
        if failure == "overwrite":
            return args["output"].fill_(1)
        if failure == "mutate_inputs":
            args["tensors"]["query"].zero_()
        if failure == "interrupt":
            raise KeyboardInterrupt("test interruption")
        return torch.ones_like(args["output"])

    args["matched_call"] = matched
    with pytest.raises((ValueError, KeyboardInterrupt)):
        run_layer_zero_probe(**args)
    record = json.loads((args["directory"] / "record.json").read_text())
    assert record["status"] == "failed" and "consumed_source" not in record
    assert record["selected_source"] == "fa2_shadow" and record["output_restored_to_native"]
    assert (args["output"] == 2).all()
    assert not (args["directory"] / "tensors.safetensors").exists()


@pytest.mark.parametrize(
    "failure", ["serialize", "tensor_write", "receipt_write", "receipt_interrupt", "persistent_receipt"]
)
def test_persistence_failure_restores_native_and_never_leaves_success(call, monkeypatch, failure):
    args, _ = call
    calls = []
    original_report = probe._write_report
    original_open = Path.open

    def fail_save(_):
        raise RuntimeError("serialization failed")

    def fail_open(path, *positional, **kwargs):
        if path.name == "tensors.safetensors":
            raise OSError("tensor storage unavailable")
        return original_open(path, *positional, **kwargs)

    def fail_report(directory, report):
        calls.append(report["status"])
        if failure == "persistent_receipt":
            if len(calls) == 1:
                original_report(directory, report)
            raise OSError("receipt storage unavailable")
        if len(calls) == 1:
            if failure == "receipt_interrupt":
                raise KeyboardInterrupt("interrupted after copy")
            raise OSError("receipt storage unavailable")
        original_report(directory, report)

    if failure == "serialize":
        monkeypatch.setattr(probe, "save", fail_save)
    elif failure == "tensor_write":
        monkeypatch.setattr(Path, "open", fail_open)
    else:
        monkeypatch.setattr(probe, "_write_report", fail_report)
    with pytest.raises((RuntimeError, OSError, KeyboardInterrupt)):
        run_layer_zero_probe(**args)
    assert (args["output"] == 2).all()
    if failure == "persistent_receipt":
        assert not (args["directory"] / "record.json").exists()
    else:
        record = json.loads((args["directory"] / "record.json").read_text())
        assert record["status"] == "failed" and record["output_restored_to_native"]
        assert record["selected_source"] == "fa2_shadow" and "consumed_source" not in record
        assert record["output_copy_completed"] == failure.startswith("receipt_")


def test_fa2_inputs_use_live_values_and_preserve_trainer_layout(call):
    args, _ = call
    query, key, value, kwargs = prepare_fa2_arguments(args["reference"], args["tensors"], "cpu")
    for name, actual in (("query", query), ("key", key), ("value", value)):
        facts = args["reference"][0]["layout"][name]
        assert actual.stride() == tuple(facts["stride"]) and actual.data_ptr() % 256 == facts["data_ptr_mod_256"]
        assert torch.equal(actual[0].transpose(0, 1), args["tensors"][name])
    assert kwargs == args["reference"][0]["kwargs"]


def forward_record(repeat, arm):
    return {
        "session": "session",
        "case_id": "one",
        "engine": "sampler",
        "checkpoint": "weights",
        "policy_version": 0,
        "settings": {"precision": "bf16"},
        "simulation": True,
        "completed": True,
        "repeat_id": repeat,
        "arm": arm,
        "cache_reset": {"repeat_id": repeat, "acknowledged": True},
        "tensors": {
            "input_ids": torch.tensor([3, 4]),
            "positions": torch.tensor([0, 1]),
            "score_positions": torch.tensor([0, 1]),
            "logprobs": torch.tensor([-1.0, -2.0]),
            "norm_output": torch.ones(2, 4),
            "layer1_input": torch.ones(2, 4),
        },
    }


def controls():
    return {
        "native": [forward_record("n1", "native"), forward_record("n2", "native")],
        "shadow": [forward_record(name, "shadow") for name in ("a1", "a2", "a3")],
        "matched": [forward_record("b1", "matched"), forward_record("b2", "matched")],
    }


def test_stable_controls_retain_per_token_effect():
    rows = controls()
    for row in rows["matched"]:
        row["tensors"]["logprobs"] += torch.tensor([0.25, -0.25])
    result = assess_whole_forward_controls(**rows)
    assert result["attribution_allowed"]
    assert result["intervention_effect"]["tensors"]["logprobs"]["absolute_differences"] == [0.25, 0.25]


@pytest.mark.parametrize("where", ["native", "shadow", "matched"])
def test_any_individual_repeat_variation_blocks_attribution(where):
    rows = controls()
    rows[where][-1]["tensors"]["norm_output"][0, 0] += 0.001
    assert not assess_whole_forward_controls(**rows)["attribution_allowed"]


def test_additional_boundary_tensor_drift_blocks_attribution():
    rows = controls()
    for group in rows.values():
        for row in group:
            row["tensors"]["layer0_query"] = torch.ones(2, 3)
    rows["shadow"][-1]["tensors"]["layer0_query"][1, 1] += 1
    result = assess_whole_forward_controls(**rows)
    assert not result["attribution_allowed"]
    assert result["controls"][-2]["tensors"]["layer0_query"]["different_elements"] == 1


@pytest.mark.parametrize("positions", [[1], [0, 2], [1, 1], [-1, 0]])
def test_shifted_or_invalid_score_positions_rejected(positions):
    a, b = forward_record("one", "native"), forward_record("two", "native")
    a["tensors"]["score_positions"] = torch.tensor([0])
    a["tensors"]["logprobs"] = torch.tensor([-1.0])
    b["tensors"]["score_positions"] = torch.tensor(positions)
    b["tensors"]["logprobs"] = torch.full((len(positions),), -1.0)
    with pytest.raises(ValueError):
        compare_forward_repeats(a, b)


def test_score_cardinality_cannot_be_inferred():
    a, b = forward_record("one", "native"), forward_record("two", "native")
    b["tensors"]["logprobs"] = b["tensors"]["logprobs"][:1]
    with pytest.raises(ValueError, match="cardinality"):
        compare_forward_repeats(a, b)


@pytest.mark.parametrize(
    "change",
    [
        "positions",
        "float_ids",
        "float_positions",
        "negative_ids",
        "batched_ids",
        "short_positions",
        "empty_ids",
        "norm_output",
        "layer1_input",
        "empty_boundary",
    ],
)
def test_matching_but_incomplete_forward_records_rejected(change):
    rows = controls()
    for group in rows.values():
        for row in group:
            tensors = row["tensors"]
            if change == "positions":
                tensors["positions"] += 1
            elif change == "float_ids":
                tensors["input_ids"] = tensors["input_ids"].float()
            elif change == "float_positions":
                tensors["positions"] = tensors["positions"].float()
            elif change == "negative_ids":
                tensors["input_ids"][0] = -1
            elif change == "batched_ids":
                tensors["input_ids"] = tensors["input_ids"].unsqueeze(0)
            elif change == "short_positions":
                tensors["positions"] = tensors["positions"][:1]
            elif change == "empty_ids":
                tensors["input_ids"] = tensors["input_ids"][:0]
            elif change == "empty_boundary":
                tensors["layer1_input"] = torch.empty(2, 0)
            else:
                tensors[change] = tensors[change][:1]
    with pytest.raises(ValueError):
        assess_whole_forward_controls(**rows)


def test_trainer_repeats_require_no_cache_without_sampler_reset():
    a, b = forward_record("one", "native"), forward_record("two", "native")
    for row in (a, b):
        row.update(engine="trainer", cache_reset=None)
        row["settings"]["use_cache"] = False
    assert compare_forward_repeats(a, b)["byte_exact"]
    b["cache_reset"] = {"repeat_id": "two", "acknowledged": True}
    with pytest.raises(ValueError, match="Trainer must disable cache"):
        compare_forward_repeats(a, b)
    b["cache_reset"] = None
    b["settings"]["use_cache"] = True
    with pytest.raises(ValueError, match="Trainer must disable cache"):
        compare_forward_repeats(a, b)
    b["engine"] = "other"
    with pytest.raises(ValueError, match="Unknown full-forward engine"):
        compare_forward_repeats(a, b)


def test_sampler_intervention_cannot_be_assessed_as_trainer():
    rows = controls()
    for group in rows.values():
        for row in group:
            row.update(engine="trainer", cache_reset=None)
            row["settings"]["use_cache"] = False
    with pytest.raises(ValueError, match="sampler forwards"):
        assess_whole_forward_controls(**rows)


@pytest.mark.parametrize("change", ["identity", "reset", "tokens", "missing", "same_repeat", "settings", "nonfinite"])
def test_unbound_forward_control_rejected(change):
    a, b = forward_record("one", "native"), forward_record("two", "native")
    if change == "identity":
        b["checkpoint"] = "other"
    elif change == "reset":
        b["cache_reset"]["acknowledged"] = False
    elif change == "tokens":
        b["tensors"]["input_ids"][0] = 8
    elif change == "missing":
        del b["tensors"]["layer1_input"]
    elif change == "same_repeat":
        b["repeat_id"] = "one"
        b["cache_reset"]["repeat_id"] = "one"
    elif change == "settings":
        b["settings"]["precision"] = "float32"
    elif change == "nonfinite":
        b["tensors"]["logprobs"][0] = float("nan")
    with pytest.raises(ValueError):
        compare_forward_repeats(a, b)
