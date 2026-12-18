"""Explicit layer-zero diagnostic primitives; no installation or launch on import.

Kernel callbacks and full-forward orchestration are supplied by a future native
driver. CPU fixtures qualify these contracts, never a GPU attention backend.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save

from prime_rl.utils.attention_observer import layout, require, same_bytes, validate_sampler_rows
from prime_rl.utils.attention_replay import compare_operands, load_observation, restore_layout, trainer_kwargs
from prime_rl.utils.hidden_observer import _snapshot
from prime_rl.utils.parity_capture import digest


def load_trainer_reference(observation, plan, journal):
    event, tensors = load_observation(observation, plan, journal)
    require(not event["sampler"] and event["layer"] == 0, "Require a completed layer-zero trainer reference")
    return event, tensors


def _snapshots(tensors):
    return {name: _snapshot(value) for name, value in tensors.items() if name != "output"}


def _validate_tokens(input_ids, positions, size, *, trainer=False):
    shape = (1, size) if trainer else (size,)
    require(tuple(input_ids.shape) == tuple(positions.shape) == shape, "Require complete unpadded token/position rows")
    require(
        input_ids.dtype in (torch.int32, torch.int64) and positions.dtype in (torch.int32, torch.int64),
        "Token IDs and positions must be integers",
    )
    require(bool((input_ids >= 0).all()), "Negative token IDs are unsupported")
    require(positions.reshape(-1).tolist() == list(range(size)), "Positions must cover the complete request")


def validate_call(reference, event, tensors, *, repeat_id, cache_reset):
    """Require the same complete fixed probe and exact pre-attention operands."""
    trainer, values = reference
    require(type(event["layer"]) is int and event["layer"] == trainer["layer"] == 0, "Only layer zero may change")
    require(not trainer["sampler"] and event["sampler"], "Require trainer reference and sampler call")
    require(isinstance(repeat_id, str) and repeat_id, "A repeat identity is required")
    require(
        cache_reset == {"repeat_id": repeat_id, "acknowledged": True}, "Missing matching cache-reset acknowledgment"
    )
    require(trainer["forward_context"]["phase"] == event["forward_context"]["phase"] == "fixed", "Fixed probes only")
    require(trainer["runtime"] == event["runtime"], "Trainer/sampler runtime metadata differs")
    require(trainer["evidence"]["plan"] == event["forward_context"]["plan"], "Fresh reference belongs to another plan")
    options = event["kernel_options"]
    require(
        set(options)
        <= {
            "num_actual_tokens",
            "causal",
            "sliding_window",
            "softcap",
            "max_query_len",
            "max_seq_len",
            "scale",
            "cache_dtype",
            "use_td",
            "seq_threshold_3D",
            "num_par_softmax_segments",
            "segment_buffers",
        },
        "Unknown sampler kernel options",
    )
    size = options["num_actual_tokens"]
    require(type(size) is int and size > 0, "Positive full query length required")
    require(
        options["causal"] is True and options["sliding_window"] == [-1, -1] and options["softcap"] == 0,
        "Unsupported sampler mask/window/softcap",
    )
    require(options["max_query_len"] == options["max_seq_len"] == size, "Chunked/prefix/decode calls are unsupported")
    require(tensors["seq_lens"].tolist() == [size], "Require one full uncached request")
    _validate_tokens(tensors["input_ids"], tensors["positions"], size)
    _validate_tokens(values["input_ids"], values["positions"], size, trainer=True)
    validate_sampler_rows(tensors, size)
    require(
        trainer["module_options"] == {"is_causal": True, "layer_idx": 0, "attn_implementation": "flash_attention_2"},
        "Unexpected trainer attention module",
    )
    kwargs = trainer["kwargs"]
    require(
        set(kwargs) <= {"dropout", "scaling", "sliding_window", "softcap", "is_causal", "use_cache"},
        "Unknown trainer scalar options",
    )
    require(
        kwargs.get("dropout", 0) == 0 and kwargs.get("sliding_window") is None and not kwargs.get("softcap"),
        "Unsupported trainer attention options",
    )
    require(
        kwargs.get("is_causal", True) is True and kwargs.get("use_cache", False) is False,
        "Unexpected causal/cache option",
    )
    require("attention_mask" not in values, "Trainer padding masks are unsupported")
    tensor_kwargs = {name for name in values if name.startswith("kwarg_")}
    require(
        tensor_kwargs
        <= {
            "kwarg_position_ids",
            "kwarg_cu_seq_lens_q",
            "kwarg_cu_seq_lens_k",
            "kwarg_max_length_q",
            "kwarg_max_length_k",
        },
        "Unknown trainer tensor options",
    )
    for name in tensor_kwargs:
        require(values[name].dtype in (torch.int32, torch.int64), "Trainer index options must be integers")
        actual = values[name].reshape(-1).tolist()
        expected = list(range(size)) if name == "kwarg_position_ids" else [size] if "max_length" in name else [0, size]
        require(actual == expected, "Unsupported trainer tensor option: " + name)
    require(options["scale"] == kwargs["scaling"] == 128**-0.5, "Attention scaling differs")
    require(tuple(tensors["query"].shape) == (size, 32, 128), "Require Prelude 32-head queries")
    require(
        tuple(tensors["key"].shape) == tuple(tensors["value"].shape) == (size, 8, 128), "Require Prelude 8-head K/V"
    )
    require(
        all(tensors[name].dtype == torch.bfloat16 for name in ("query", "key", "value", "kv_cache")),
        "Unquantized BF16 required",
    )
    require(options["cache_dtype"] in ("auto", "bfloat16"), "Quantized cache is unsupported")
    comparison = compare_operands(reference, (event, tensors))
    for name, result in comparison["operands"].items():
        require(
            (result["full_context"] if name.startswith("cached_") else result)["exact"],
            "Trainer/sampler operands differ: " + name,
        )
    require(tuple(values["output"].shape) == (1, size, 32, 128), "Trainer output must be [1,N,H,D]")
    require(values["output"].dtype == torch.bfloat16, "Trainer output must be BF16")
    return comparison


def prepare_fa2_arguments(reference, sampler_tensors, device):
    """Restore trainer layouts using live sampler values, not saved trainer QKV."""
    event, values = reference
    query, key, value = (
        restore_layout(_snapshot(sampler_tensors[name]).transpose(0, 1).unsqueeze(0), event["layout"][name], device)
        for name in ("query", "key", "value")
    )
    return query, key, value, trainer_kwargs(event, values, device)


def _write_report(directory, report):
    raw = json.dumps(report, indent=2, allow_nan=False) + "\n"
    temporary = directory / "record.json.tmp"
    temporary.write_text(raw)
    temporary.replace(directory / "record.json")


def run_layer_zero_probe(
    *, arm, reference, event, tensors, output, native_call, matched_call, directory, repeat_id, cache_reset
):
    """Run both callbacks, gate on fresh trainer output, then select consumed bytes.

    The driver must verify native callback source/runtime/dispatch. This function
    does not install callbacks or claim that an injected callback is native FA2.
    """
    require(arm in ("shadow", "matched"), "Explicit shadow or matched arm required")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "kind": "matched_attention_probe",
        "status": "started",
        "arm": arm,
        "selected_source": "triton_native" if arm == "shadow" else "fa2_shadow",
        "output_copy_attempted": False,
        "output_copy_completed": False,
        "consumed_verified": False,
        "repeat_id": repeat_id,
        "simulation": reference[0]["evidence"]["simulation"],
        "gpu_execution": output.device.type == "cuda",
        "native_callback_qualified": False,
        "scope": "Output-selection core only; actual callback source/dispatch and whole-forward completion require separate evidence",
    }
    native = None
    try:
        event = copy.deepcopy(event)
        reference = (copy.deepcopy(reference[0]), {name: _snapshot(value) for name, value in reference[1].items()})
        before = _snapshots(tensors)
        report["operands"] = validate_call(reference, event, before, repeat_id=repeat_id, cache_reset=cache_reset)
        require(report["simulation"] or output.device.type == "cuda", "CPU fixtures must remain simulated")
        expected = reference[1]["output"][0]
        require(output.shape == expected.shape and output.dtype == expected.dtype, "Sampler output axes/dtype differ")
        initial_layout = layout(output)
        initial_pointer = output.data_ptr()
        returned = native_call()
        require(returned is output, "Native callback must return its original output buffer")
        native = _snapshot(output)
        require(torch.isfinite(native).all(), "Nonfinite native output")
        alternate = matched_call()
        require(alternate.shape == output.shape and alternate.dtype == output.dtype, "FA2 output axes/dtype differ")
        matched = _snapshot(alternate)
        require(
            torch.isfinite(matched).all() and same_bytes(matched, expected),
            "FA2 output differs from fresh trainer reference",
        )
        require(same_bytes(_snapshot(output), native), "Matched callback overwrote the native output buffer")
        require(
            layout(output) == initial_layout and output.data_ptr() == initial_pointer,
            "Output layout or storage changed",
        )
        after = _snapshots(tensors)
        require(
            before.keys() == after.keys() and all(same_bytes(before[k], after[k]) for k in before),
            "Kernel callback mutated captured inputs/cache",
        )
        consumed = native if arm == "shadow" else matched
        recorded = {"input_" + name: value for name, value in before.items()}
        recorded.update(triton_native=native, fa2_shadow=matched, consumed=consumed.clone(), trainer_reference=expected)
        raw = save(recorded)
        with (directory / "tensors.safetensors").open("xb") as stream:
            stream.write(raw)
        report["output_copy_attempted"] = True
        output.copy_(consumed.to(output.device))
        report["output_copy_completed"] = True
        require(
            layout(output) == initial_layout and same_bytes(_snapshot(output), consumed), "Consumed output copy failed"
        )
        report["consumed_verified"] = True
        report.update(
            status="returned",
            case_id=event["verified_case_id"],
            layer=0,
            trainer_evidence=reference[0]["evidence"],
            forward_context=event["forward_context"],
            cache_reset=cache_reset,
            consumed_source="triton_native" if arm == "shadow" else "fa2_shadow",
            tensor_file="tensors.safetensors",
            tensor_sha256=hashlib.sha256(raw).hexdigest(),
            output_layout=initial_layout,
            whole_forward_completed=False,
        )
        _write_report(directory, report)
    except BaseException as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        report.pop("consumed_source", None)
        report["output_restored_to_native"] = False
        if native is not None:
            try:
                require(
                    layout(output) == initial_layout and output.data_ptr() == initial_pointer,
                    "Cannot restore changed output layout/storage",
                )
                output.copy_(native.to(output.device))
                require(same_bytes(_snapshot(output), native), "Native output restoration failed")
                report["output_restored_to_native"] = True
            except BaseException as restoration_error:
                report["restoration_error"] = repr(restoration_error)
                error.add_note("Native output restoration failed: " + repr(restoration_error))
        try:
            (directory / "record.json").unlink(missing_ok=True)
            _write_report(directory, report)
        except BaseException as persistence_error:
            error.add_note("Failure receipt could not be saved: " + repr(persistence_error))
        raise
    return output, report


def compare_forward_repeats(left, right):
    """Compare complete identified forwards; retain per-token scores and tensors."""
    required = {"input_ids", "positions", "score_positions", "logprobs", "norm_output", "layer1_input"}
    for row in (left, right):
        require(row["completed"] is True and required <= row["tensors"].keys(), "Incomplete full-forward record")
        require(row["engine"] in ("trainer", "sampler"), "Unknown full-forward engine")
        if row["engine"] == "sampler":
            require(
                row["cache_reset"] == {"repeat_id": row["repeat_id"], "acknowledged": True},
                "Missing repeat cache reset",
            )
        else:
            require(
                row["cache_reset"] is None and row["settings"].get("use_cache") is False, "Trainer must disable cache"
            )
        values = row["tensors"]
        size = values["input_ids"].numel()
        require(size > 0, "Empty full-forward token vector")
        _validate_tokens(values["input_ids"], values["positions"], size)
        for boundary in ("norm_output", "layer1_input"):
            value = values[boundary]
            require(value.ndim == 2 and value.shape[0] == size and value.shape[1] > 0, "Incomplete boundary token rows")
        indices = values["score_positions"]
        require(
            indices.ndim == 1 and indices.dtype in (torch.int32, torch.int64) and indices.numel() > 0,
            "Scored token positions must be a nonempty integer vector",
        )
        require(
            values["logprobs"].ndim == 1 and values["logprobs"].numel() == indices.numel(),
            "Score cardinality differs from token positions",
        )
        require(
            bool((indices >= 0).all())
            and bool((indices < values["input_ids"].numel()).all())
            and indices.tolist() == sorted(set(indices.tolist())),
            "Invalid or duplicate scored token positions",
        )
    require(left["repeat_id"] != right["repeat_id"], "Duplicate repeat identity")
    for key in ("session", "case_id", "engine", "checkpoint", "policy_version", "settings", "simulation"):
        require(left[key] == right[key], "Repeat identity differs: " + key)
    lt, rt = left["tensors"], right["tensors"]
    require(lt.keys() == rt.keys(), "Repeat tensor inventory differs")
    identities = {"input_ids", "positions", "score_positions"}
    for key in identities:
        require(same_bytes(lt[key], rt[key]), "Repeat token/position identity differs")
    result = {}
    for name in sorted(lt.keys() - identities):
        a, b = lt[name].detach().cpu(), rt[name].detach().cpu()
        require(a.shape == b.shape and a.dtype == b.dtype, "Repeat tensor shape/dtype differs")
        require(torch.isfinite(a).all() and torch.isfinite(b).all(), "Nonfinite full-forward tensor")
        delta = (a.double() - b.double()).abs()
        result[name] = {
            "byte_exact": same_bytes(a, b),
            "different_elements": int(torch.count_nonzero(delta)),
            "max_abs": delta.max().item(),
            "mean_abs": delta.mean().item(),
            "left_sha256": hashlib.sha256(save({name: a.contiguous()})).hexdigest(),
            "right_sha256": hashlib.sha256(save({name: b.contiguous()})).hexdigest(),
        }
        if name == "logprobs":
            result[name]["absolute_differences"] = delta.reshape(-1).tolist()
    return {
        "left_repeat": left["repeat_id"],
        "right_repeat": right["repeat_id"],
        "tensors": result,
        "score_positions": lt["score_positions"].tolist(),
        "byte_exact": all(row["byte_exact"] for row in result.values()),
        "settings_digest": digest(left["settings"]),
    }


def assess_whole_forward_controls(*, native, shadow, matched):
    require(len(native) == 2 and len(shadow) == 3 and len(matched) == 2, "Require native2, shadow2+rollback, matched2")
    rows = [*native, *shadow, *matched]
    require(all(row["engine"] == "sampler" for row in rows), "Intervention controls must be sampler forwards")
    require(len({row["repeat_id"] for row in rows}) == 7, "Repeat IDs must be distinct")
    require(
        all(row["arm"] == "native" for row in native)
        and all(row["arm"] == "shadow" for row in shadow)
        and all(row["arm"] == "matched" for row in matched),
        "Mislabeled control arms",
    )
    controls = [compare_forward_repeats(native[0], row) for row in [native[1], *shadow]]
    controls.append(compare_forward_repeats(matched[0], matched[1]))
    effect = compare_forward_repeats(shadow[0], matched[0])
    return {
        "controls": controls,
        "intervention_effect": effect,
        "attribution_allowed": all(row["byte_exact"] for row in controls),
        "scope": "Repeat stability and individual differences only; driver must bind execution order, callback source and dispatch. No numerical/backend or optimizer qualification",
    }
