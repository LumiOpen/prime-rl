"""CPU fault tests for operand provenance and replay gates; no GPU qualification."""

import copy
import hashlib
import json

import pytest
import torch
from safetensors.torch import save

from prime_rl.utils.attention_observer import compact_blocks, dense_cache, layout, validate_sampler_rows
from prime_rl.utils.attention_replay import (
    compare_operands,
    comparison_scope,
    gated_comparison,
    load_observation,
    restore_layout,
)
from prime_rl.utils.parity_capture import attention_layers, digest


def cache_fixture():
    # BHN2D with a distinctive value at every physical slot/head/channel.
    cache = torch.arange(5 * 2 * 4 * 6).reshape(5, 2, 4, 6).float()
    table = torch.tensor([[3, 1, -999], [3, 4, -999]], dtype=torch.int32)
    lengths = torch.tensor([7, 5], dtype=torch.int32)
    return cache, table, lengths


def test_compaction_retains_shared_blocks_tail_and_logical_order():
    cache, table, lengths = cache_fixture()
    compact, remapped, blocks = compact_blocks(cache, table, lengths)
    assert blocks == [3, 1, 4]
    assert remapped.tolist() == [[0, 1, 0], [0, 2, 0]]
    assert torch.equal(compact, cache[[3, 1, 4]])
    keys, values, offsets = dense_cache(cache, table, lengths)
    expected = torch.cat(
        [cache[[3, 1]].transpose(1, 2).reshape(-1, 2, 6)[:7], cache[[3, 4]].transpose(1, 2).reshape(-1, 2, 6)[:5]]
    )
    assert torch.equal(keys, expected[..., :3])
    assert torch.equal(values, expected[..., 3:])
    assert offsets.tolist() == [0, 7, 12]
    cache.zero_()
    assert compact.count_nonzero() > 0  # no alias with active cache


@pytest.mark.parametrize("change", ["negative", "outside", "missing", "zero", "batch", "float"])
def test_bad_cache_tables_fail(change):
    cache, table, lengths = cache_fixture()
    if change == "negative":
        table[0, 0] = -1
    if change == "outside":
        table[0, 0] = 5
    if change == "missing":
        lengths[0] = 20
    if change == "zero":
        lengths[0] = 0
    if change == "batch":
        lengths = lengths[:1]
    if change == "float":
        table = table.float()
    with pytest.raises(ValueError):
        compact_blocks(cache, table, lengths)


def sampler_rows():
    cache, table, _ = cache_fixture()
    table = table[:1]
    lengths = torch.tensor([7], dtype=torch.int32)
    compact, remapped, physical = compact_blocks(cache, table, lengths)
    key, value, _ = dense_cache(cache, table, lengths)
    return {
        "query_start_loc": torch.tensor([0, 3], dtype=torch.int32),
        "seq_lens": lengths,
        "positions": torch.tensor([4, 5, 6, 0]),
        "input_ids": torch.tensor([8, 9, 10, 0]),
        "slot_mapping": torch.tensor([4, 5, 6, -1]),
        "block_table": table,
        "kv_cache": compact,
        "compact_block_table": remapped,
        "key": key[-3:],
        "value": value[-3:],
    }


def test_chunked_query_uses_actual_rows_and_updated_prefix_cache():
    validate_sampler_rows(sampler_rows(), 3)


@pytest.mark.parametrize("change", ["position", "slot", "key", "value", "offset", "length", "missing_ids"])
def test_chunk_and_cache_misalignment_is_rejected(change):
    tensors = sampler_rows()
    if change == "position":
        tensors["positions"][0] = 0
    if change == "slot":
        tensors["slot_mapping"][0] = 0
    if change == "key":
        tensors["key"][0, 0, 0] += 1
    if change == "value":
        tensors["value"][0, 0, 0] += 1
    if change == "offset":
        tensors["query_start_loc"][1] = 2
    if change == "length":
        tensors["seq_lens"][0] = 2
    if change == "missing_ids":
        tensors["input_ids"] = tensors["input_ids"][:2]
    with pytest.raises(ValueError):
        validate_sampler_rows(tensors, 3)


@pytest.mark.parametrize("kind", ["transpose", "slice", "broadcast", "compact"])
def test_restore_preserves_values_strides_and_alignment(kind):
    source = torch.arange(128).reshape(4, 4, 8).float()
    if kind == "transpose":
        source = source.transpose(1, 2)
    if kind == "slice":
        source = source[1:, :, 1:5]
    if kind == "broadcast":
        source = source[:1, :1, :1].expand(2, 4, 8)
    facts = layout(source)
    values = source.clone()
    if kind == "compact":
        values = values[[1, 3]]
    restored = restore_layout(values, facts, "cpu")
    assert torch.equal(restored, values)
    assert restored.stride() == source.stride()
    assert restored.data_ptr() % 256 == source.data_ptr() % 256


def test_inconsistent_overlapping_stride_cannot_create_success():
    value = torch.arange(4).float()
    facts = {**layout(value), "stride": [0]}
    with pytest.raises(ValueError, match="inconsistent"):
        restore_layout(value, facts, "cpu")


def test_native_replay_mismatch_never_calls_alternate():
    output = torch.zeros(3, 2, 4)

    def forbidden():
        pytest.fail("Alternate kernel must not run after native replay mismatch")

    result = gated_comparison(output, output + 1e-6, forbidden)
    assert result["qualified"] is False
    assert result["alternate_comparison"] is None


def test_exact_native_replay_reports_scoped_deltas():
    output = torch.zeros(3, 2, 4)
    result = gated_comparison(output, output.clone(), lambda: output + 0.125)
    assert result["qualified"] is True
    assert result["alternate_comparison"]["max_abs"] == 0.125
    assert result["max_abs_by_query_head"] == [0.125, 0.125]
    assert result["max_abs_by_query_token"] == [0.125] * 3


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_output_is_never_qualified(value):
    output = torch.full((3, 2, 4), value)
    with pytest.raises(ValueError, match="Nonfinite"):
        gated_comparison(output, output, lambda: output)


@pytest.mark.parametrize(
    "settings",
    [
        {"capture_attention_layers": [0]},
        {"capture_hidden_vectors": True, "capture_attention_layers": [2]},
        {"capture_hidden_vectors": True, "capture_attention_layers": [False]},
        {"capture_hidden_vectors": True, "capture_attention_layers": [0, 0]},
        {"capture_hidden_vectors": True, "capture_attention_layers": "0"},
    ],
)
def test_attention_capture_requires_explicit_supported_scope(settings):
    with pytest.raises(ValueError):
        attention_layers(settings)


def test_attention_capture_default_and_selected_layers():
    assert attention_layers({}) == []
    assert attention_layers({"capture_hidden_vectors": True, "capture_attention_layers": [0, 1]}) == [0, 1]


def write_tensor_record(path, event, tensors):
    raw = save(tensors)
    event = {
        **event,
        "tensor_file": path.with_suffix(".safetensors").name,
        "tensor_sha256": hashlib.sha256(raw).hexdigest(),
        "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in tensors.items()},
    }
    path.with_suffix(".safetensors").write_bytes(raw)
    path.write_text(json.dumps(event))


@pytest.fixture
def evidence(tmp_path):
    directory = tmp_path / "hidden" / "attention"
    directory.mkdir(parents=True)
    files = {"config.json": "sha256:example", "weights.safetensors": "sha256:example"}
    plan = {
        "simulation": True,
        "checkpoints": {"A": {"files": files}},
        "phases": {
            "fixed": {
                "checkpoint": "A",
                "policy_version": 0,
                "probes": [{"case_id": "one", "prompt_token_ids": [4, 8, 9]}],
            }
        },
    }
    checkpoint = digest(files)
    events = []

    def emit(event, payload):
        record = {
            "sequence": len(events) + 1,
            "previous": events[-1]["receipt"] if events else None,
            "event": event,
            "payload": payload,
        }
        record["receipt"] = digest(record)
        events.append(record)
        return record

    emit("opened", {"plan": digest(plan), "phase": "fixed"})
    start = emit("forward_start", {"checkpoint": checkpoint, "policy_version": 0, "sequence_lengths": [3]})
    emit("forward_end", {"checkpoint": checkpoint, "policy_version": 0, "start_sequence": start["sequence"]})
    context = {
        "plan": digest(plan),
        "phase": "fixed",
        "checkpoint": checkpoint,
        "policy_version": 0,
        "forward_start_receipt": start["receipt"],
        "forward_start_sequence": start["sequence"],
    }
    identity = {k: context[k] for k in ("plan", "phase", "checkpoint", "policy_version")}
    tensors = {
        "input_ids": torch.tensor([[4, 8, 9]]),
        "positions": torch.tensor([[0, 1, 2]]),
        "query": torch.ones(1, 2, 3, 4),
        "key": torch.ones(1, 1, 3, 4),
        "value": torch.ones(1, 1, 3, 4),
        "projection_input": torch.ones(1, 3, 8),
        "output": torch.ones(1, 3, 2, 4),
    }
    event = {
        "schema_version": 1,
        "kind": "prime_rl_attention_operand_observation",
        "attention_returned": True,
        "sampler": False,
        "layer": 0,
        "identity": identity,
        "forward_context": context,
        "hidden_forward_record": "forward-000001.json",
    }
    hidden = {"forward_completed": True, "capture_error": None, "identity": identity, "forward_context": context}
    observation = directory / "attention.json"
    write_tensor_record(observation, event, tensors)
    write_tensor_record(
        directory.parent / "forward-000001.json", hidden, {k: tensors[k] for k in ("input_ids", "positions")}
    )
    plan_path, journal_path = tmp_path / "plan.json", tmp_path / "journal.jsonl"
    plan_path.write_text(json.dumps(plan))
    journal_path.write_text("\n".join(json.dumps(event) for event in events))
    return observation, plan_path, journal_path


def test_complete_observation_joins_original_native_forward_and_probe(evidence):
    event, tensors = load_observation(*evidence)
    assert event["verified_case_id"] == "one"
    assert event["evidence"]["simulation"] is True


@pytest.mark.parametrize(
    "change",
    [
        "tensor_bytes",
        "hidden_incomplete",
        "context",
        "checkpoint",
        "probe",
        "journal_chain",
        "missing_end",
        "input_ids",
        "positions",
        "inventory",
    ],
)
def test_incomplete_stale_or_mismatched_evidence_fails(evidence, change):
    observation, plan, journal = evidence
    if change == "tensor_bytes":
        observation.with_suffix(".safetensors").write_bytes(b"corrupted")
    elif change == "hidden_incomplete":
        hidden = observation.parent.parent / "forward-000001.json"
        value = json.loads(hidden.read_text())
        value["forward_completed"] = False
        hidden.write_text(json.dumps(value))
    elif change in ("context", "checkpoint", "inventory"):
        value = json.loads(observation.read_text())
        if change == "context":
            value["forward_context"]["forward_start_receipt"] = "sha256:other"
        if change == "checkpoint":
            value["identity"]["checkpoint"] = "sha256:other"
        if change == "inventory":
            value["tensors"]["query"]["shape"] = [1, 3]
        observation.write_text(json.dumps(value))
    elif change == "probe":
        value = json.loads(plan.read_text())
        value["phases"]["fixed"]["probes"][0]["prompt_token_ids"][0] = 5
        plan.write_text(json.dumps(value))
    elif change in ("journal_chain", "missing_end"):
        lines = journal.read_text().splitlines()
        if change == "missing_end":
            lines.pop()
        else:
            value = json.loads(lines[1])
            value["payload"]["checkpoint"] = "changed"
            lines[1] = json.dumps(value)
        journal.write_text("\n".join(lines))
    else:
        from prime_rl.utils.attention_replay import tensor_record

        value, tensors = tensor_record(observation)
        tensors[change].view(-1)[0] += 1
        write_tensor_record(observation, value, tensors)
    with pytest.raises(ValueError):
        load_observation(*evidence)


def test_cross_engine_operands_are_separate_from_attention_output(evidence):
    trainer = load_observation(*evidence)
    event, tensors = trainer
    other = {**copy.deepcopy(event), "sampler": True, "kernel_options": {"num_actual_tokens": 2}}
    sampled = {
        "positions": torch.tensor([1, 2]),
        "input_ids": torch.tensor([8, 9]),
        "projection_input": tensors["projection_input"][:, 1:].clone(),
        **{k: tensors[k][0].transpose(0, 1)[1:].clone() for k in ("query", "key", "value")},
    }
    cache = torch.cat((tensors["key"][0], tensors["value"][0]), dim=-1).unsqueeze(0)
    sampled.update(
        kv_cache=cache,
        compact_block_table=torch.tensor([[0]], dtype=torch.int32),
        seq_lens=torch.tensor([3], dtype=torch.int32),
    )
    sampled["query"][0, 0, 0] += 1
    result = compare_operands(trainer, (other, sampled))
    assert result["operands"]["projection_input"]["exact"]
    assert not result["operands"]["query"]["exact"]
    assert result["operands"]["key"]["exact"]
    assert result["operands"]["cached_key"]["prefix"]["exact"]
    sampled["kv_cache"][0, 0, 0, 0] += 1
    changed = compare_operands(trainer, (other, sampled))
    assert changed["operands"]["key"]["exact"]
    assert not changed["operands"]["cached_key"]["prefix"]["exact"]
    assert not changed["operands"]["cached_key"]["full_context"]["exact"]
    event["runtime"], other["runtime"] = {"FA_backend": "CK"}, {"FA_backend": "triton"}
    other["identity"]["native"] = {"prefix_caching": True}
    scope = comparison_scope(trainer, (other, sampled))
    assert scope["allowed"] and not scope["peer_native_runtime_match"]
    assert not scope["opposite_native_qualified"]
    assert scope["interpretation"] == "same_runtime_counterfactual"
    other["forward_context"]["checkpoint"] = "other"
    with pytest.raises(ValueError, match="identities"):
        compare_operands(trainer, (other, sampled))


def test_cpu_qwen_observer_preserves_outputs_gradients_and_rng(tmp_path, monkeypatch):
    """CPU eager attention is a fixture; exercise hooks on real HF Qwen3 modules."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward

    from prime_rl.utils import attention_observer as observer_module
    from prime_rl.utils.hidden_observer import HiddenObserver

    torch.manual_seed(17)
    config = Qwen3Config(
        vocab_size=23,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    # Only the native kernel is shimmed. Model projections, Q/K norms, RoPE,
    # hook lifetimes, returned outputs and autograd are exercised unchanged.
    model.config._attn_implementation = "flash_attention_2"
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_2", eager_attention_forward)
    monkeypatch.setattr(observer_module, "runtime_pin", lambda: {"simulation": True})
    monkeypatch.setattr(observer_module, "trainer_dispatch", lambda *args: {"simulation": True})
    ids, positions = torch.tensor([[4, 8, 9]]), torch.arange(3).unsqueeze(0)
    expected = model(ids, position_ids=positions).logits
    expected.float().square().sum().backward()
    gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
    model.zero_grad()
    hidden = HiddenObserver(model, tmp_path / "hidden", {"phase": "fixed"}, require_context=True)
    attention = observer_module.AttentionObserver(model, hidden, [0, 1])
    hidden.attention_observer = attention
    hidden.set_context({"forward_start_receipt": "cpu-fixture"})
    rng = torch.get_rng_state().clone()
    actual = model(ids, position_ids=positions).logits
    actual.float().square().sum().backward()
    assert torch.equal(actual, expected)
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(torch.equal(parameter.grad, gradients[name]) for name, parameter in model.named_parameters())
    from prime_rl.utils.attention_replay import tensor_record

    observations = sorted((tmp_path / "hidden" / "attention").glob("*.json"))
    assert len(observations) == 2
    for index, path in enumerate(observations):
        event, tensors = tensor_record(path)
        assert event["layer"] == index
        assert tensors["query"].shape == (1, 2, 3, 8)
        assert tensors["key"].shape == (1, 1, 3, 8)
        assert tensors["output"].shape == (1, 3, 2, 8)
        assert event["hidden_forward_record"] == "forward-000001.json"
    hidden.close()
    assert ALL_ATTENTION_FUNCTIONS["flash_attention_2"] is eager_attention_forward
    assert not hidden.handles and not attention.handles


def test_layout_preserves_unused_tail_nan_payload_and_signed_zero():
    # Integer bits preserve NaN payload, +0, -0 and a normal finite value.
    bits = torch.tensor([0x3F800000, 0, 0x7FC00001, -2147483648], dtype=torch.int32)
    source = bits.view(torch.float32).reshape(1, 1, 2, 2)
    restored = restore_layout(source.clone(), layout(source), "cpu")
    assert torch.equal(restored.reshape(-1).view(torch.int32), bits)
    key, value, _ = dense_cache(restored, torch.tensor([[0]], dtype=torch.int32), torch.tensor([1], dtype=torch.int32))
    assert torch.isfinite(key).all() and torch.isfinite(value).all()


def test_exact_replay_rejects_signed_zero_change():
    positive = torch.zeros(1, 1, 1)
    negative = -positive
    result = gated_comparison(positive, negative, lambda: pytest.fail("Alternate must remain blocked"))
    assert not result["qualified"] and result["native_replay"]["max_abs"] == 0.0


def test_unpaired_replay_is_explicitly_a_counterfactual():
    scope = comparison_scope(({}, {}), None)
    assert scope["allowed"] and scope["interpretation"] == "same_runtime_counterfactual"
    assert scope["peer_native_runtime_match"] is None and not scope["opposite_native_qualified"]


def test_alternate_failure_keeps_exact_native_evidence_and_reports_error():
    def unavailable():
        raise RuntimeError("Native GPU API rejected the call")

    output = torch.zeros(1, 2, 4)
    result = gated_comparison(output, output.clone(), unavailable)
    assert result["qualified"] and result["native_replay"]["exact"]
    assert result["alternate_comparison"] is None
    assert result["alternate_error"] == {"type": "RuntimeError", "message": "Native GPU API rejected the call"}


def test_nonfinite_alternate_keeps_native_evidence_without_qualification():
    output = torch.zeros(1, 2, 4)
    result = gated_comparison(output, output.clone(), lambda: torch.full_like(output, float("nan")))
    assert result["native_replay"]["exact"] and result["alternate_comparison"] is None
    assert result["alternate_error"]["type"] == "ValueError"
