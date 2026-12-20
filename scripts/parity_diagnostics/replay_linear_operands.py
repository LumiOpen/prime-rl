"""Replay retained full native linear operands and exact prefixes on one GPU."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import torch
from safetensors.torch import load_file, save

from prime_rl.utils.attention_observer import layout, same_bytes
from prime_rl.utils.linear_operand_probe import (
    bf16_reduction_diagnostic,
    linear_runtime_controls,
    native_terminal_context,
    observe_terminals,
    require,
    write,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(left, right):
    require(left.shape == right.shape and left.dtype == right.dtype, "Compared operand outputs differ in shape/dtype")
    finite = bool(torch.isfinite(left).all() and torch.isfinite(right).all())
    return {
        "exact_bytes": same_bytes(left, right),
        "finite": finite,
        "different_elements": int((left != right).sum()),
        "elements": left.numel(),
        "left_nonfinite": int((~torch.isfinite(left)).sum()),
        "right_nonfinite": int((~torch.isfinite(right)).sum()),
        "max_abs": float((left.float() - right.float()).abs().max()) if finite else None,
    }


def restore(tensor, original):
    require(
        list(tensor.shape) == original["shape"] and str(tensor.dtype) == original["dtype"],
        "Saved tensor layout identity differs",
    )
    shape, stride, offset = original["shape"], original["stride"], original["storage_offset"]
    require(
        all(size > 0 for size in shape) and all(step >= 0 for step in stride) and offset >= 0,
        "Unsupported tensor layout",
    )
    span = offset + 1 + sum((size - 1) * step for size, step in zip(shape, stride, strict=True))
    require(span <= tensor.numel() * 4 + offset, "Refuse disproportionate backing storage")
    backing = torch.empty(span, device="cuda", dtype=tensor.dtype)
    result = backing.as_strided(shape, stride, offset)
    result.copy_(tensor)
    require(result.data_ptr() % 256 == original["data_ptr_mod_256"], "Replayed operand alignment differs")
    return result


def load_capture(root, case, projection):
    require(re.fullmatch(r"[A-Za-z0-9_.-]+", case), "Unsafe native request identifier")
    candidates = []
    for path in root.glob("operand-*.json"):
        record = json.loads(path.read_text())
        if record["forward_context"]["case_id"] == case and record["projection"] == projection:
            candidates.append((path, record))
    require(len(candidates) == 1, "Require one bound operand capture for each case/projection")
    path, record = candidates[0]
    require(
        record.get("schema_version") == 1
        and record.get("kind") == "native_linear_operand_capture"
        and record.get("qualification") is False,
        "Unsupported native operand capture record",
    )
    tensors = {}
    pins = {path.name: sha(path)}
    for field in ("tensor", "resident"):
        name = record[field + "_file"]
        require(Path(name).name == name, "Operand artifact path must be a basename")
        target = root / name
        require(sha(target) == record[field + "_sha256"], "Operand artifact bytes changed")
        pins[name] = sha(target)
        loaded = load_file(target, device="cpu")
        require(not set(tensors) & set(loaded), "Duplicate operand tensor key")
        tensors.update(loaded)
    require(record["identity"]["generation"] == 1, "Require the retained B generation one")
    return record, tensors, pins


def validate_native_route(calls, full, short, *, operand, intervention):
    """Bind existing operations to their own capture without suppressing new routes."""
    inventory = full["selectors"]["terminal_endpoints"]
    require(
        calls and all(inventory.get(row["name"]) == row["callable"] for row in calls),
        "Observed native replay endpoint implementation differs from capture inventory",
    )
    if not intervention and operand in ("full", "short"):
        captured = full if operand == "full" else short
        require(
            [(row["name"], row["callable"]) for row in calls]
            == [(row["name"], row["callable"]) for row in captured["terminal_calls"]],
            "Observed actual-operand replay route differs from its capture",
        )


def replay_pair(root, output, full_case, short_case, projection, *, repeats, reduction_off):
    full, ft, fp = load_capture(root, full_case, projection)
    short, st, sp = load_capture(root, short_case, projection)
    for field in ("checkpoint", "generation", "load_nonce", "plan"):
        require(full["identity"][field] == short["identity"][field], "Replay pair crosses a native load")
    require(
        full["selectors"] == short["selectors"] and full["apply_source"] == short["apply_source"],
        "Replay pair source/selectors differ",
    )
    require(
        same_bytes(ft["weight"], st["weight"])
        and ("bias" in ft) == ("bias" in st)
        and ("bias" not in ft or same_bytes(ft["bias"], st["bias"])),
        "Resident pair weights differ",
    )
    require(
        all(full["source_layout"][name] == short["source_layout"][name] for name in ("weight", "bias")),
        "Resident pair weight/bias layouts differ",
    )
    length = st["input"].shape[1]
    require(
        ft["input"].shape[1] > length
        and same_bytes(ft["input_ids"][:length], st["input_ids"])
        and same_bytes(ft["positions"][:length], st["positions"]),
        "Require an exact retained token/position prefix",
    )
    require(ft["input"].dtype == ft["weight"].dtype == torch.bfloat16, "Keep the captured BF16 operator operands")
    x = restore(ft["input"], full["source_layout"]["input"])
    y = restore(st["input"], short["source_layout"]["input"])
    weight = restore(ft["weight"], full["source_layout"]["weight"])
    bias = None if "bias" not in ft else restore(ft["bias"], full["source_layout"]["bias"])
    operands = {"full": x, "short": y, "prefix_of_full": x[:, :length, :]}
    from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

    tgemm, selectors = native_terminal_context()
    require(selectors == full["selectors"], "Actual replay dispatch selectors/source differ from capture")
    native = dispatch_unquantized_gemm()
    runs, values = [], {}
    arms = [("native", False), ("torch_linear", False)]
    if reduction_off:
        arms.append(("native_bf16_reduction_off", True))
    baseline_flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    for arm, changed in arms:
        for name, operand in operands.items():
            for repetition in range(repeats):
                with bf16_reduction_diagnostic(changed) as flag:
                    with observe_terminals(operand, weight, bias, tgemm=tgemm) as calls:
                        result = (
                            torch.nn.functional.linear(operand, weight, bias)
                            if arm == "torch_linear"
                            else native(None, operand, weight, bias)
                        )
                    require(calls, "No actual replay endpoint observed")
                    if arm != "torch_linear":
                        validate_native_route(calls, full, short, operand=name, intervention=changed)
                    torch.cuda.synchronize()
                    snapshot = result.detach().cpu().clone().contiguous()
                require(
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction == baseline_flag,
                    "Replay did not restore BF16 reduction state",
                )
                stem = f"{projection}-{full_case}-{arm}-{name}-{repetition}"
                raw = save({"output": snapshot})
                with (output / (stem + ".safetensors")).open("xb") as stream:
                    stream.write(raw)
                runs.append(
                    {
                        "arm": arm,
                        "operand": name,
                        "repetition": repetition,
                        "flag": dict(flag),
                        "input_layout": layout(operand),
                        "weight_layout": layout(weight),
                        "terminal_calls": calls,
                        "tensor_file": stem + ".safetensors",
                        "tensor_sha256": hashlib.sha256(raw).hexdigest(),
                    }
                )
                values.setdefault((arm, name), []).append(snapshot)
    comparisons = []
    for (arm, name), outputs in values.items():
        for repetition, item in enumerate(outputs[1:], 1):
            comparisons.append(
                {"kind": "repeat", "arm": arm, "operand": name, "repetition": repetition, **metrics(outputs[0], item)}
            )
    for arm, _ in arms:
        comparisons.append(
            {
                "kind": "length_on_same_full_input",
                "arm": arm,
                **metrics(values[(arm, "full")][0][:, :length, :], values[(arm, "prefix_of_full")][0]),
            }
        )
    for name in operands:
        comparisons.append(
            {
                "kind": "native_vs_direct_torch",
                "operand": name,
                **metrics(values[("native", name)][0], values[("torch_linear", name)][0]),
            }
        )
        if reduction_off:
            comparisons.append(
                {
                    "kind": "diagnostic_bf16_reduction_off_vs_native",
                    "operand": name,
                    **metrics(values[("native", name)][0], values[("native_bf16_reduction_off", name)][0]),
                }
            )
    for name, tensors in (("full", ft), ("short", st)):
        comparisons.append(
            {
                "kind": "capture_vs_native_replay",
                "operand": name,
                **metrics(tensors["output"], values[("native", name)][0]),
            }
        )
    require(native_terminal_context()[1] == selectors, "Native selectors changed during replay")
    report = {
        "kind": "native_linear_operator_replay",
        "qualification": False,
        "projection": projection,
        "full_case": full_case,
        "short_case": short_case,
        "input_pins": {**fp, **sp},
        "full_prefix_vs_actual_short_input": metrics(ft["input"][:, :length, :], st["input"]),
        "load": full["identity"],
        "selectors": selectors,
        "runs": runs,
        "comparisons": comparisons,
        "scope": "Retained BF16 operands; optional flag arm is a restored diagnostic intervention, not a production change.",
    }
    write(output / f"{projection}-{full_case}.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pair", nargs=2, action="append", required=True, metavar=("FULL_CASE", "SHORT_CASE"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--diagnostic-disable-bf16-reduction", action="store_true")
    args = parser.parse_args()
    require(args.repeats >= 2, "At least two operator repeats are required")
    require(
        torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.version.hip,
        "Expose exactly one allocated ROCm device",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    before = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    execution = {
        "scheduler": {name: os.environ.get(name) for name in ("SLURM_JOB_ID", "SLURM_STEP_ID")},
        "linear_runtime": linear_runtime_controls(),
        "bf16_reduced_precision_reduction": before,
    }
    write(args.output / "execution.json", execution)
    try:
        with torch.inference_mode():
            results = [
                replay_pair(
                    args.capture,
                    args.output,
                    full,
                    short,
                    projection,
                    repeats=args.repeats,
                    reduction_off=args.diagnostic_disable_bf16_reduction,
                )
                for full, short in args.pair
                for projection in ("q_proj", "o_proj")
            ]
        require(
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction == before,
            "Final replay flag restoration failed",
        )
        write(
            args.output / "result.json",
            {
                "status": "replay_complete",
                "qualification": False,
                "reports": len(results),
                "source_sha256": sha(Path(__file__)),
                "flag_restored": True,
                "execution_sha256": sha(args.output / "execution.json"),
                "scope": "Completion is not numerical equality; retain and independently review every raw comparison.",
            },
        )
    except BaseException as error:
        write(
            args.output / "failed.json",
            {
                "status": "failed",
                "error": str(error),
                "bf16_flag_restored": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction == before,
            },
        )
        raise


if __name__ == "__main__":
    main()
