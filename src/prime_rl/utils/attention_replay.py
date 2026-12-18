"""Replay observed attention before attributing differences to a kernel.

Run in the same frozen GPU runtime as capture. CPU functions validate evidence;
no CPU fallback stands in for either native attention implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load

from prime_rl.utils.attention_observer import (
    dense_cache,
    require,
    runtime_pin,
    same_bytes,
    source_pin,
    trainer_dispatch,
    validate_sampler_rows,
)
from prime_rl.utils.parity_capture import digest


def tensor_record(path):
    record = json.loads(path.read_text())
    name = record["tensor_file"]
    require(Path(name).name == name, "Unsafe tensor filename")
    raw = (path.parent / name).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == record["tensor_sha256"], "Tensor digest mismatch")
    tensors = load(raw)
    require(
        record["tensors"] == {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in tensors.items()},
        "Tensor inventory mismatch",
    )
    return record, tensors


def validate_journal(path, plan, context):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    previous = None
    for sequence, event in enumerate(events, 1):
        receipt = event["receipt"]
        require(
            event["sequence"] == sequence
            and event["previous"] == previous
            and digest({k: v for k, v in event.items() if k != "receipt"}) == receipt,
            "Journal chain mismatch",
        )
        previous = receipt
    require(
        events
        and events[0]["event"] == "opened"
        and events[0]["payload"]["plan"] == digest(plan)
        and events[0]["payload"]["phase"] == "fixed",
        "Journal belongs to another plan/phase",
    )
    starts = [event for event in events if event["receipt"] == context["forward_start_receipt"]]
    require(len(starts) == 1 and starts[0]["event"] == "forward_start", "Missing original forward-start receipt")
    start = starts[0]
    require(start["sequence"] == context["forward_start_sequence"], "Forward sequence mismatch")
    ends = [
        event
        for event in events
        if event["event"] == "forward_end" and event["payload"]["start_sequence"] == start["sequence"]
    ]
    require(len(ends) == 1 and ends[0]["sequence"] > start["sequence"], "Missing original completed forward")
    for event in (start, ends[0]):
        require(
            all(event["payload"][k] == context[k] for k in ("checkpoint", "policy_version")), "Forward identity changed"
        )
    require(
        not any(
            event["event"] == "failed" and start["sequence"] <= event["sequence"] <= ends[0]["sequence"]
            for event in events
        ),
        "Native forward failed",
    )
    return start


def load_observation(path, plan_path, journal_path):
    path, plan_path, journal_path = map(Path, (path, plan_path, journal_path))
    event, tensors = tensor_record(path)
    plan = json.loads(plan_path.read_text())
    require(
        event["schema_version"] == 1
        and event["kind"] == "prime_rl_attention_operand_observation"
        and event["attention_returned"] is True,
        "Incomplete attention observation",
    )
    context = event["forward_context"]
    require(context["phase"] == "fixed" and context["plan"] == digest(plan), "Attention plan/phase mismatch")
    require(
        all(event["identity"][k] == context[k] for k in ("plan", "phase", "checkpoint", "policy_version")),
        "Attention load/context mismatch",
    )
    name = event["hidden_forward_record"]
    require(Path(name).name == name, "Unsafe hidden record filename")
    hidden, rows = tensor_record(path.parent.parent / name)
    require(
        hidden["forward_completed"] is True
        and hidden["capture_error"] is None
        and hidden["forward_context"] == context
        and hidden["identity"] == event["identity"],
        "Missing matching completed model forward",
    )
    for key in ("input_ids", "positions"):
        require(torch.equal(tensors[key].reshape(-1), rows[key].reshape(-1)), "Attention/model token rows mismatch")
    expected_checkpoint = plan["checkpoints"][plan["phases"]["fixed"]["checkpoint"]]
    require(
        context["checkpoint"] == digest(expected_checkpoint["files"])
        and context["policy_version"] == plan["phases"]["fixed"]["policy_version"],
        "Observation checkpoint/policy differs from plan",
    )
    start = validate_journal(journal_path, plan, context)
    size = event["kernel_options"]["num_actual_tokens"] if event["sampler"] else tensors["query"].shape[2]
    if event["sampler"]:
        validate_sampler_rows(tensors, size)
    else:
        require(
            tensors["query"].shape[0] == 1 and tensors["input_ids"].numel() == size,
            "Trainer must have one complete unpadded sequence",
        )
        require(
            torch.equal(tensors["positions"].reshape(-1), torch.arange(size, dtype=tensors["positions"].dtype)),
            "Trainer positions must cover one full sequence",
        )
    ids, positions = tensors["input_ids"].reshape(-1)[:size].tolist(), tensors["positions"].reshape(-1)[:size].tolist()
    candidates = [
        probe
        for probe in plan["phases"]["fixed"]["probes"]
        if (not event["sampler"] or probe["case_id"] == context["case_id"])
        and positions
        and max(positions) < len(probe["prompt_token_ids"])
        and [probe["prompt_token_ids"][p] for p in positions] == ids
    ]
    require(len(candidates) == 1, "Observed tokens/positions do not identify one retained fixed probe")
    if event["sampler"]:
        require(
            start["payload"]["token_ids"] == candidates[0]["prompt_token_ids"]
            and start["payload"]["case_id"] == candidates[0]["case_id"],
            "Sampler request differs from planned probe",
        )
    else:
        require(
            start["payload"]["sequence_lengths"] == [size] and size == len(candidates[0]["prompt_token_ids"]),
            "Trainer probe is incomplete",
        )
    event["verified_case_id"] = candidates[0]["case_id"]
    event["evidence"] = {
        "observation": hashlib.sha256(path.read_bytes()).hexdigest(),
        "plan": digest(plan),
        "journal": hashlib.sha256(journal_path.read_bytes()).hexdigest(),
        "simulation": plan["simulation"],
    }
    return event, tensors


def restore_layout(value, facts, device):
    """Preserve strides and pointer alignment modulo 256, including broadcast views.

    Compacted cache blocks retain the original block stride. Absolute addresses
    and physical block IDs cannot be reproduced; exact native replay gates use.
    """
    require(value.ndim == len(facts["stride"]) and all(s >= 0 for s in facts["stride"]), "Unsupported source strides")
    require(str(value.dtype) == facts["dtype"], "Replay dtype changed")
    shape, strides = tuple(value.shape), tuple(facts["stride"])
    require(all(n > 0 for n in shape), "Cannot replay empty tensors")
    count = 1 + sum((n - 1) * s for n, s in zip(shape, strides))
    base = torch.empty(count + 256, dtype=value.dtype, device=device)
    byte_offset = (facts["data_ptr_mod_256"] - base.data_ptr()) % 256
    require(byte_offset % value.element_size() == 0, "Unrepresentable source alignment")
    target = base.as_strided(shape, strides, byte_offset // value.element_size())
    index = tuple(slice(0, 1) if s == 0 else slice(None) for s in strides)
    target[index].copy_(value[index])
    require(same_bytes(target.cpu(), value), "Source strides overlap inconsistent values")
    require(target.data_ptr() % 256 == facts["data_ptr_mod_256"], "Replay alignment mismatch")
    return target


def metrics(left, right):
    require(left.shape == right.shape and left.dtype == right.dtype, "Comparison shape/dtype mismatch")
    require(torch.isfinite(left).all() and torch.isfinite(right).all(), "Nonfinite attention output")
    delta = (left.float() - right.float()).abs()
    return {
        "exact": same_bytes(left, right),
        "max_abs": delta.max().item(),
        "mean_abs": delta.mean().item(),
        "rms": delta.square().mean().sqrt().item(),
        "different_elements": int(torch.count_nonzero(delta)),
        "elements": delta.numel(),
    }


def gated_comparison(native_output, captured_output, alternate):
    """Never execute or interpret an alternate kernel after unqualified replay."""
    native = metrics(native_output, captured_output)
    result = {"native_replay": native, "qualified": native["exact"], "alternate_comparison": None}
    if native["exact"] and alternate is not None:
        try:
            other = alternate()
            comparison = metrics(native_output, other)
            delta = (native_output.float() - other.float()).abs()
            result["max_abs_by_query_head"] = delta.amax(dim=(0, 2)).cpu().tolist()
            result["max_abs_by_query_token"] = delta.amax(dim=(1, 2)).cpu().tolist()
            result["alternate_comparison"] = comparison
        except Exception as error:
            # Retain successful native replay, but the CLI exits nonzero for a
            # failed counterfactual rather than silently skipping it.
            result["alternate_error"] = {"type": type(error).__name__, "message": str(error)}
    return result


def triton_call(query, cache, table, starts, lengths, options, *, output, scales=(None, None), buffers=None):
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    key, value = cache.transpose(1, 2).split(cache.shape[-1] // 2, dim=-1)
    unified_attention(
        q=query,
        k=key,
        v=value,
        out=output,
        cu_seqlens_q=starts,
        max_seqlen_q=options["max_query_len"],
        seqused_k=lengths,
        max_seqlen_k=options["max_seq_len"],
        softmax_scale=options["scale"],
        causal=options["causal"],
        window_size=tuple(options["sliding_window"]),
        block_table=table,
        softcap=options["softcap"],
        q_descale=None,
        k_descale=scales[0],
        v_descale=scales[1],
        seq_threshold_3D=options.get("seq_threshold_3D"),
        num_par_softmax_segments=options.get("num_par_softmax_segments"),
        use_td=options.get("use_td", False),
        **(buffers or {}),
    )
    return output


def replay_sampler(event, tensors, device, *, compare=True):
    from flash_attn import flash_attn_varlen_func
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    require(source_pin(TritonAttentionImpl.forward) == event["native_attention"], "Native sampler source changed")
    options, facts = event["kernel_options"], event["layout"]
    query = restore_layout(tensors["query"], facts["query"], device)
    cache = restore_layout(tensors["kv_cache"], facts["kv_cache"], device)
    table = restore_layout(tensors["compact_block_table"], facts["block_table"], device)
    starts = restore_layout(tensors["query_start_loc"], facts["query_start_loc"], device)
    lengths = restore_layout(tensors["seq_lens"], facts["seq_lens"], device)
    output = restore_layout(torch.zeros_like(tensors["output"]), facts["output"], device)
    scales = tuple(restore_layout(tensors[name], facts[name], device) for name in ("k_scale", "v_scale"))
    buffers = {
        name: None
        if item is None
        else restore_layout(
            torch.zeros(item["shape"], dtype=getattr(torch, item["dtype"].removeprefix("torch."))), item, device
        )
        for name, item in options["segment_buffers"].items()
    }
    native = triton_call(query, cache, table, starts, lengths, options, output=output, scales=scales, buffers=buffers)

    def alternate():
        key, value, cu_k = dense_cache(tensors["kv_cache"], tensors["compact_block_table"], tensors["seq_lens"])
        return flash_attn_varlen_func(
            query,
            key.to(device),
            value.to(device),
            starts,
            cu_k.to(device),
            options["max_query_len"],
            options["max_seq_len"],
            dropout_p=0.0,
            softmax_scale=options["scale"],
            causal=options["causal"],
            window_size=tuple(options["sliding_window"]),
            softcap=options["softcap"],
        )

    result = gated_comparison(native, tensors["output"].to(device), alternate if compare else None)
    result["apis"] = {"native": event["native_attention"], "alternate": source_pin(flash_attn_varlen_func)}
    result["operand_scope"] = (
        "Same-runtime FA2 counterfactual on identical Q and logical cached K/V, including prefix. Not the opposite native engine: FA2 gathers valid rows and preserves causal offset, scale/window."
    )
    return result


def trainer_kwargs(event, tensors, device):
    return {
        **event["kwargs"],
        **{
            name.removeprefix("kwarg_"): restore_layout(value, event["layout"][name], device)
            for name, value in tensors.items()
            if name.startswith("kwarg_")
        },
    }


def replay_trainer(event, tensors, device, *, compare=True):
    from transformers.integrations.flash_attention import flash_attention_forward

    require(source_pin(flash_attention_forward) == event["native_attention"], "Native trainer source changed")
    options = event["module_options"]
    module = SimpleNamespace(
        is_causal=options["is_causal"],
        layer_idx=options["layer_idx"],
        config=SimpleNamespace(_attn_implementation=options["attn_implementation"]),
    )
    query, key, value = [
        restore_layout(tensors[name], event["layout"][name], device) for name in ("query", "key", "value")
    ]
    kwargs = trainer_kwargs(event, tensors, device)
    mask = (
        restore_layout(tensors["attention_mask"], event["layout"]["attention_mask"], device)
        if "attention_mask" in tensors
        else None
    )
    require(trainer_dispatch(query, mask, kwargs) == event["fa_dispatch"], "Native FA2 dispatch changed")
    native = flash_attention_forward(module, query, key, value, mask, **kwargs)[0].squeeze(0)

    def alternate():
        require(
            mask is None or bool(mask.bool().all()),
            "Cross-kernel trainer comparison excludes padding; native replay is still valid",
        )
        size, heads, dim = key.shape[2], key.shape[1], key.shape[3]
        require(query.shape[2] == size, "Trainer cross-kernel comparison requires complete self-attention")
        for name in ("cu_seq_lens_q", "cu_seq_lens_k"):
            if name in kwargs and kwargs[name] is not None:
                require(kwargs[name].tolist() == [0, size], "Trainer comparison excludes packed examples")
        # An explicit counterfactual layout; sampler native replay establishes
        # whether real paged allocation/segmentation contributes to the delta.
        block_size = 16
        blocks = math.ceil(size / block_size)
        cache = torch.zeros((blocks, heads, block_size, 2 * dim), dtype=key.dtype, device=device)
        packed = torch.cat((key[0].transpose(0, 1), value[0].transpose(0, 1)), dim=-1)
        for block in range(blocks):
            chunk = packed[block * block_size : (block + 1) * block_size]
            cache[block, :, : len(chunk)].copy_(chunk.transpose(0, 1))
        window = kwargs.get("sliding_window")
        triton_options = {
            "max_query_len": size,
            "max_seq_len": size,
            "scale": kwargs.get("scaling"),
            "causal": kwargs.get("is_causal") if kwargs.get("is_causal") is not None else module.is_causal,
            "sliding_window": (-1, -1) if window is None or size <= window else (window - 1, window - 1),
            "softcap": kwargs.get("softcap") or 0.0,
        }
        require(triton_options["scale"] is not None, "Require explicit trainer attention scale")
        q = query[0].transpose(0, 1)
        return triton_call(
            q,
            cache,
            torch.arange(blocks, dtype=torch.int32, device=device).unsqueeze(0),
            torch.tensor([0, size], dtype=torch.int32, device=device),
            torch.tensor([size], dtype=torch.int32, device=device),
            triton_options,
            output=torch.empty_like(q),
            scales=tuple(torch.ones((), dtype=torch.float32, device=device).expand(1, heads) for _ in range(2)),
        )

    result = gated_comparison(native, tensors["output"].squeeze(0).to(device), alternate if compare else None)
    result["apis"] = {
        "native": source_pin(flash_attention_forward),
        "alternate": "vllm.unified_attention; explicit 16-slot, unsegmented layout",
    }
    result["operand_scope"] = (
        "Original HF FA2 dispatch replay; same-runtime Triton counterfactual on identical Q/K/V in an explicit paged layout. Not the opposite native engine."
    )
    return result


def compare_operands(trainer, sampler):
    """Report pre-attention differences separately; do not call them kernel drift."""
    left, lt = trainer
    right, rt = sampler
    require(not left["sampler"] and right["sampler"], "Require trainer then sampler")
    require(
        left["layer"] == right["layer"] and left["verified_case_id"] == right["verified_case_id"], "Layer/case mismatch"
    )
    for key in ("checkpoint", "policy_version", "plan", "phase"):
        require(left["forward_context"][key] == right["forward_context"][key], "Operand identities differ")
    size = right["kernel_options"]["num_actual_tokens"]
    positions = rt["positions"].reshape(-1)[:size].long()
    require(
        torch.equal(lt["input_ids"].reshape(-1)[positions], rt["input_ids"].reshape(-1)[:size]),
        "Operand token rows differ",
    )
    result = {}
    for name in ("projection_input", "query", "key", "value"):
        a = lt[name][0].transpose(0, 1) if name != "projection_input" else lt[name].reshape(-1, lt[name].shape[-1])
        b = rt[name] if name != "projection_input" else rt[name].reshape(-1, rt[name].shape[-1])[:size]
        result[name] = metrics(a[positions], b)
    full_key, full_value, _ = dense_cache(rt["kv_cache"], rt["compact_block_table"], rt["seq_lens"])
    prefix = len(full_key) - size
    for name, actual in (("key", full_key), ("value", full_value)):
        expected = lt[name][0].transpose(0, 1)[: len(actual)]
        result["cached_" + name] = {
            "full_context": metrics(expected, actual),
            "prefix": metrics(expected[:prefix], actual[:prefix]) if prefix else None,
            "current_chunk": metrics(expected[prefix:], actual[prefix:]),
        }
    return {
        "layer": left["layer"],
        "case_id": left["verified_case_id"],
        "rows": positions.tolist(),
        "operands": result,
        "scope": "Projection input and post-QK-normalization/RoPE Q/K/V; layer 1 may propagate earlier attention differences. Not a full-model qualification.",
    }


def comparison_scope(observation, peer):
    """Keep same-runtime kernel counterfactuals distinct from opposite-native claims."""
    scope = {
        "allowed": True,
        "interpretation": "same_runtime_counterfactual",
        "opposite_native_qualified": False,
        "reason": "Exact replay gates a kernel counterfactual on captured operands; it does not reproduce the other engine's dispatch/layout",
    }
    if peer is None:
        return {**scope, "peer_native_runtime_match": None, "prefix_provenance": "not_joined"}
    event, _ = observation
    trainer, sampler = (peer, observation) if event["sampler"] else (observation, peer)
    operands = compare_operands(trainer, sampler)
    return {
        **scope,
        "runtimes": {"trainer": trainer[0]["runtime"], "sampler": sampler[0]["runtime"]},
        "peer_native_runtime_match": trainer[0]["runtime"] == sampler[0]["runtime"],
        "operand_comparison": operands,
        "prefix_provenance": "not_joined; full consumed cache values compared directly with trainer K/V",
        "prefix_caching": sampler[0]["identity"]["native"]["prefix_caching"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--peer-observation", type=Path)
    parser.add_argument("--peer-journal", type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a fresh replay output path")
    require(bool(args.peer_observation) == bool(args.peer_journal), "Provide both peer observation and peer journal")
    event, tensors = load_observation(args.observation, args.plan, args.journal)
    peer = load_observation(args.peer_observation, args.plan, args.peer_journal) if args.peer_observation else None
    comparison = comparison_scope((event, tensors), peer)
    from prime_rl.utils import attention_observer

    require(
        event["observer_sha256"] == hashlib.sha256(Path(attention_observer.__file__).read_bytes()).hexdigest(),
        "Capture observer source changed",
    )
    require(str(args.device).startswith("cuda"), "Native replay requires an actual GPU")
    torch.cuda.set_device(args.device)
    require(
        runtime_pin() == event["runtime"],
        "Replay requires the identical frozen kernel runtime, flags and GPU architecture",
    )
    replay = replay_sampler if event["sampler"] else replay_trainer
    with torch.inference_mode():
        result = replay(event, tensors, args.device, compare=comparison["allowed"])
    result["comparison_scope"] = comparison
    result.update(
        schema_version=1,
        kind="prime_rl_attention_operand_replay",
        evidence=event["evidence"],
        layer=event["layer"],
        case_id=event["verified_case_id"],
        runtime=event["runtime"],
        replay_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="Diagnostic only. Exact native replay is necessary; no tolerance or full-model parity qualification changes.",
    )
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "qualified": result["qualified"],
                "native_replay": result["native_replay"],
                "alternate_comparison": result["alternate_comparison"],
                "alternate_error": result.get("alternate_error"),
            }
        )
    )
    return 2 if "alternate_error" in result else 0 if result["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
