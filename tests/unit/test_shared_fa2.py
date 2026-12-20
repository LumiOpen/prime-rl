"""CPU layout/causal contracts; fake dispatch never qualifies the GPU kernel."""

from types import SimpleNamespace

import pytest
import torch

from prime_rl.inference.shared_fa2 import SharedFA2Attention, dispatch, gather_paged_kv, prepare_call


@pytest.fixture
def operands():
    cache = torch.arange(6 * 2 * 2 * 16).reshape(6, 2, 2, 16).to(torch.bfloat16)
    meta = SimpleNamespace(
        causal=True,
        use_cascade=False,
        num_actual_tokens=3,
        query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
        seq_lens=torch.tensor([3, 2], dtype=torch.int32),
        block_table=torch.tensor([[2, 0], [1, -999]], dtype=torch.int32),
        slot_mapping=torch.tensor([5, 0, 3]),
        max_query_len=2,
        max_seq_len=3,
    )
    expected = torch.cat((cache[2].transpose(0, 1), cache[0].transpose(0, 1)[:1], cache[1].transpose(0, 1)))
    current = expected[[1, 2, 4]]
    impl = SimpleNamespace(
        num_heads=4,
        num_kv_heads=2,
        head_size=8,
        kv_cache_dtype="auto",
        alibi_slopes=None,
        scale=8**-0.5,
        logits_soft_cap=0.0,
        sliding_window=(1, 0),
    )
    query = torch.zeros(3, 4, 8, dtype=torch.bfloat16)
    return query, current[..., :8].contiguous(), current[..., 8:].contiguous(), cache, meta, impl


def test_shuffled_paged_cache_preserves_batch_gqa_and_discards_tail(operands):
    query, key, value, cache, meta, impl = operands
    dk, dv, cu = gather_paged_kv(cache, meta.block_table, meta.seq_lens)
    assert cu.tolist() == [0, 3, 5]
    assert torch.equal(dk[0], cache[2, :, 0, :8])
    assert torch.equal(dk[2], cache[0, :, 0, :8])
    assert torch.equal(dv[3], cache[1, :, 0, 8:])
    args = prepare_call(*operands)
    seen = {}

    def varlen(q, k, v, cq, ck, mq, mk, **options):
        seen.update(cq=cq.tolist(), ck=ck.tolist(), maxima=(mq, mk), options=options)
        rows = []
        for a, b, ka, kb in zip(cq[:-1], cq[1:], ck[:-1], ck[1:]):
            for position in range(int(kb - ka - (b - a)), int(kb - ka)):
                start = max(0, position - options["window_size"][0])
                rows.append(v[int(ka) + start : int(ka) + position + 1].float().mean(0).repeat_interleave(2, 0))
        return torch.stack(rows).to(q.dtype)

    output, mode = dispatch(args, lambda *a, **k: pytest.fail("Prefix/decode selected dense dispatch"), varlen)
    assert mode == "varlen" and seen["cq"] == [0, 2, 3] and seen["ck"] == [0, 3, 5]
    assert seen["maxima"] == (2, 3)
    assert seen["options"] == {
        "dropout_p": 0.0,
        "softmax_scale": 8**-0.5,
        "causal": True,
        "window_size": (1, 0),
        "softcap": 0.0,
    }
    expected = torch.stack([dv[:2].float().mean(0), dv[1:3].float().mean(0), dv[3:5].float().mean(0)])
    assert torch.equal(output, expected.repeat_interleave(2, 1).to(torch.bfloat16))


def test_complete_prefill_uses_dense_kernel_without_squeezing_heads(operands):
    query, key, value, cache, meta, impl = operands
    meta.query_start_loc = torch.tensor([0, 3], dtype=torch.int32)
    meta.seq_lens, meta.block_table = meta.seq_lens[:1], meta.block_table[:1]
    meta.slot_mapping = torch.tensor([4, 5, 0])
    meta.max_query_len = 3
    key, value, _ = gather_paged_kv(cache, meta.block_table, meta.seq_lens)

    def dense(q, k, v, **options):
        assert q.shape == (1, 3, 4, 8) and k.shape == v.shape == (1, 3, 2, 8)
        return v.repeat_interleave(2, 2)

    output, mode = dispatch(
        prepare_call(query, key, value, cache, meta, impl),
        dense,
        lambda *a, **k: pytest.fail("Complete singleton prefill selected varlen"),
    )
    assert mode == "dense" and output.shape == query.shape


@pytest.mark.parametrize(
    "fault",
    [
        "slot",
        "slot_dtype",
        "stale",
        "offset",
        "block",
        "causal",
        "sinks",
        "max_length",
        "chunk_mask",
        "softcap",
        "fp32",
    ],
)
def test_reject_contradictory_cache_and_attention_metadata(operands, fault):
    query, key, value, cache, meta, impl = operands
    if fault == "slot":
        meta.slot_mapping[0] += 1
    elif fault == "slot_dtype":
        meta.slot_mapping = meta.slot_mapping.float() + 0.25
    elif fault == "stale":
        key[0, 0, 0] += 8
    elif fault == "offset":
        meta.query_start_loc[1] = 0
    elif fault == "block":
        meta.block_table[0, 0] = -1
    elif fault == "causal":
        meta.causal = False
    elif fault == "sinks":
        impl.sinks = torch.ones(4)
    elif fault == "max_length":
        meta.max_seq_len = 1
    elif fault == "chunk_mask":
        impl.chunk_lookback = 1
    elif fault == "softcap":
        impl.logits_soft_cap = 1.0
    else:
        query = query.float()
    with pytest.raises(ValueError):
        prepare_call(query, key, value, cache, meta, impl)


def test_every_layer_hook_restores_class_methods_even_after_failed_scope():
    class Layer:
        def forward(self, value):
            return value + 1

    layers = {i: Layer() for i in range(3)}
    originals = {i: layer.forward for i, layer in layers.items()}
    adapter = SharedFA2Attention(layers, None, None)
    assert all("forward" in layer.__dict__ for layer in layers.values())
    try:
        raise RuntimeError("diagnostic failed")
    except RuntimeError:
        receipt = adapter.close()
    assert receipt["closed"] and set(receipt["calls"]) == {0, 1, 2}
    assert all("forward" not in layer.__dict__ and layer.forward == originals[i] for i, layer in layers.items())
    assert adapter.close() == receipt


def test_hook_does_not_overwrite_or_remove_another_owner():
    class Layer:
        def forward(self, value):
            return value

    layer = Layer()
    layer.forward = lambda value: value
    with pytest.raises(ValueError, match="existing"):
        SharedFA2Attention({0: layer}, None, None)
    del layer.forward
    adapter = SharedFA2Attention({0: layer}, None, None)
    wrapper = layer.forward
    layer.forward = lambda value: value
    with pytest.raises(ValueError, match="replacement"):
        adapter.close()
    layer.forward = wrapper
    adapter.close()


@pytest.fixture
def diagnostic_receipts():
    from prime_rl.utils.parity_capture import digest

    load = {"rank": 0, "checkpoint": "sha256:a", "generation": 2, "policy_version": 1, "phase": "rollout"}
    options = {"provider_sha256": "a" * 64, "interface_sha256": "b" * 64}
    state = {
        "enabled": True,
        "receipt": {
            **{key: load[key] for key in ("rank", "checkpoint", "generation", "phase")},
            "load_state_sha256": digest(load),
            "provider": {
                "compiled_provider": {"sha256": options["provider_sha256"]},
                "interface": {"sha256": options["interface_sha256"]},
                "use_triton_rocm": False,
            },
            "layers": 3,
        },
        "calls": {str(i): {"dense": 1, "varlen": 3, "tokens": 24} for i in range(3)},
    }
    return state, load, options


@pytest.mark.parametrize("fault", [None, "weight_mutation", "stale_generation", "provider", "layer", "count"])
def test_intervention_state_binds_immutable_weight_load(diagnostic_receipts, fault):
    from prime_rl.utils.shared_fa2_parity import validate_state

    state, load, options = diagnostic_receipts
    if fault == "weight_mutation":
        load["policy_version"] = 3
    elif fault == "stale_generation":
        state["receipt"]["generation"] = 1
    elif fault == "provider":
        state["receipt"]["provider"]["compiled_provider"]["sha256"] = "c" * 64
    elif fault == "layer":
        del state["calls"]["2"]
    elif fault == "count":
        state["calls"]["2"]["varlen"] = True
    if fault is None:
        assert validate_state([state], [load], options) == state
        assert "enabled" not in load and "calls" not in load
    else:
        with pytest.raises(ValueError):
            validate_state([state], [load], options)


@pytest.mark.parametrize("phase,generated", [("fixed", 1), ("reloaded", 1), ("rollout", 1), ("rollout", 5)])
def test_request_coverage_counts_prefill_and_each_decode(diagnostic_receipts, phase, generated):
    import copy

    from prime_rl.utils.shared_fa2_parity import validate_progress

    before = diagnostic_receipts[0]
    after = copy.deepcopy(before)
    for row in after["calls"].values():
        row["dense"] += 1
        row["varlen"] += generated - 1
        row["tokens"] += 20 + generated - 1
    progress = validate_progress(before, after, phase=phase, prompt_tokens=20, output_tokens=20 + generated)
    assert progress["decode_exercised"] is (generated > 1)
    assert len(progress["per_layer"]) == 3
    after["calls"]["2"]["varlen"] += 1
    with pytest.raises(ValueError, match="coverage"):
        validate_progress(before, after, phase=phase, prompt_tokens=20, output_tokens=20 + generated)
