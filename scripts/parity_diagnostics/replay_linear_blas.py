"""Isolated BF16 F.linear backend-preference replay over immutable native operands."""

import argparse
import copy
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

import torch
from replay_linear_operands import load_capture, metrics, restore, sha
from safetensors.torch import save

from prime_rl.inference.shared_fa2 import compiled_provider_receipt
from prime_rl.utils.attention_observer import layout, runtime_pin, same_bytes
from prime_rl.utils.linear_operand_probe import native_terminal_context, observe_terminals, require, write

ARMS = ("baseline_torch", "diagnostic_prefer_hipblas", "restored_torch")


@contextmanager
def blas_preference_diagnostic(change, *, preference=None):
    preference = torch.backends.cuda.preferred_blas_library if preference is None else preference
    before = preference()
    record = {"diagnostic_intervention": change, "before": str(before), "requested": "cublas" if change else None}
    try:
        if change:
            preference("cublas")
        during = preference()
        require(
            not change or during == torch._C._BlasBackend.Cublas, "Requested hipBLAS-family preference was not applied"
        )
        require(change or during == before, "Baseline BLAS preference changed")
        record["during"] = str(during)
        yield record
    finally:
        preference(before)
        after = preference()
        record.update(after=str(after), restored=after == before)
        require(after == before, "BLAS preference restoration failed")


def require_diagnostic_selectors(actual, baseline, *, change):
    expected = copy.deepcopy(baseline)
    if change:
        expected["linear_runtime"]["preferred_blas_backend"] = str(torch._C._BlasBackend.Cublas)
    require(actual == expected, "Controls changed beyond the declared BLAS preference")


def replay_pair(root, output, full_case, short_case, projection, *, repeats):
    full, ft, fp = load_capture(root, full_case, projection)
    short, st, sp = load_capture(root, short_case, projection)
    require(full["identity"] == short["identity"], "Backend replay crosses a captured native load")
    require(full["selectors"] == short["selectors"], "Captured pair controls differ")
    require(
        full["source_layout"]["weight"] == short["source_layout"]["weight"]
        and full["source_layout"]["bias"] == short["source_layout"]["bias"]
        and same_bytes(ft["weight"], st["weight"])
        and ("bias" in ft) == ("bias" in st)
        and ("bias" not in ft or same_bytes(ft["bias"], st["bias"])),
        "Captured resident bytes/layouts differ",
    )
    for record in (full, short):
        require(
            len(record["terminal_calls"]) == 1 and record["terminal_calls"][0]["name"] == "torch.nn.functional.linear",
            "Require the actually observed direct Torch capture route",
        )
    length = st["input"].shape[1]
    require(
        ft["input"].shape[1] > length
        and same_bytes(ft["input_ids"][:length], st["input_ids"])
        and same_bytes(ft["positions"][:length], st["positions"]),
        "Captured short input is not a token/position prefix",
    )
    require(
        all(tensors[key].dtype == torch.bfloat16 for tensors in (ft, st) for key in ("input", "output", "weight")),
        "Keep captured BF16 operands/output",
    )
    x = restore(ft["input"], full["source_layout"]["input"])
    y = restore(st["input"], short["source_layout"]["input"])
    weight = restore(ft["weight"], full["source_layout"]["weight"])
    bias = None if "bias" not in ft else restore(ft["bias"], full["source_layout"]["bias"])
    operands = {"full": x, "short": y, "prefix_of_full": x[:, :length, :]}
    tgemm, baseline = native_terminal_context()
    require(baseline == full["selectors"], "Baseline selectors differ from captured native controls")
    require(
        torch.backends.cuda.preferred_blas_library() == torch._C._BlasBackend.Cublaslt,
        "Require the observed hipBLASLt-family baseline preference",
    )
    runs, values = [], {}
    for arm in ARMS:
        changed = arm == "diagnostic_prefer_hipblas"
        for name, operand in operands.items():
            for repetition in range(repeats):
                with blas_preference_diagnostic(changed) as preference:
                    _, during = native_terminal_context()
                    require_diagnostic_selectors(during, baseline, change=changed)
                    with observe_terminals(operand, weight, bias, tgemm=tgemm) as calls:
                        result = torch.nn.functional.linear(operand, weight, bias)
                    require(
                        len(calls) == 1
                        and calls[0]["name"] == "torch.nn.functional.linear"
                        and calls[0]["callable"] == baseline["terminal_endpoints"]["torch.nn.functional.linear"],
                        "Actual Torch endpoint identity differs",
                    )
                    torch.cuda.synchronize()
                    snapshot = result.detach().cpu().clone().contiguous()
                require(native_terminal_context()[1] == baseline, "Baseline controls were not restored")
                require(
                    same_bytes(
                        operand.detach().cpu(),
                        ft["input"]
                        if name == "full"
                        else st["input"]
                        if name == "short"
                        else ft["input"][:, :length, :],
                    )
                    and same_bytes(weight.detach().cpu(), ft["weight"])
                    and (bias is None or same_bytes(bias.detach().cpu(), ft["bias"])),
                    "Replay input or resident weights changed",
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
                        "preference": dict(preference),
                        "selectors_during": during,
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
        for repetition, value in enumerate(outputs[1:], 1):
            comparisons.append(
                {"kind": "repeat", "arm": arm, "operand": name, "repetition": repetition, **metrics(outputs[0], value)}
            )
    for arm in ARMS:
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
                    "kind": "arm_vs_baseline",
                    "arm": arm,
                    "operand": name,
                    **metrics(values[("baseline_torch", name)][0], values[(arm, name)][0]),
                }
            )
        for name, tensors in (("full", ft), ("short", st)):
            comparisons.append(
                {
                    "kind": "capture_vs_arm",
                    "arm": arm,
                    "operand": name,
                    **metrics(tensors["output"], values[(arm, name)][0]),
                }
            )
    report = {
        "kind": "native_linear_blas_preference_replay",
        "qualification": False,
        "projection": projection,
        "full_case": full_case,
        "short_case": short_case,
        "input_pins": {**fp, **sp},
        "load": full["identity"],
        "selectors": baseline,
        "full_prefix_vs_actual_short_input": metrics(ft["input"][:, :length, :], st["input"]),
        "runs": runs,
        "comparisons": comparisons,
        "scope": "Observed library preference, not proof of actual HIP library/algorithm; no production change.",
    }
    write(output / f"{projection}-{full_case}.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "output", "expected-runtime"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--pair", nargs=2, action="append", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    require(args.repeats == 3, "Require three repeats per declared backend arm")
    require(
        torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.version.hip,
        "Expose exactly one allocated ROCm device",
    )
    captured = json.loads(args.expected_runtime.read_text())
    provider = compiled_provider_receipt(
        captured["provider"]["compiled_provider"]["sha256"], captured["provider"]["interface"]["sha256"]
    )
    runtime = runtime_pin()
    require(
        provider == captured["provider"] and runtime == captured["runtime"],
        "Actual replay process provider/runtime differs from capture",
    )
    before = torch.backends.cuda.preferred_blas_library()
    _, selectors = native_terminal_context()
    args.output.mkdir(parents=True, exist_ok=False)
    execution = {
        "scheduler": {name: os.environ.get(name) for name in ("SLURM_JOB_ID", "SLURM_STEP_ID")},
        "provider": provider,
        "runtime": runtime,
        "selectors": selectors,
        "baseline_preference": str(before),
    }
    write(args.output / "execution.json", execution)
    try:
        with torch.inference_mode():
            for full, short in args.pair:
                for projection in ("q_proj", "o_proj"):
                    replay_pair(args.capture, args.output, full, short, projection, repeats=args.repeats)
        require(torch.backends.cuda.preferred_blas_library() == before, "Final backend preference was not restored")
        write(
            args.output / "result.json",
            {
                "status": "blas_replay_complete",
                "qualification": False,
                "reports": len(args.pair) * 2,
                "preference_restored": True,
                "source_sha256": sha(Path(__file__)),
                "operand_replay_source_sha256": sha(Path(__import__("replay_linear_operands").__file__)),
                "execution_sha256": sha(args.output / "execution.json"),
                "scope": "Completion is not numerical equality or proof of executed HIP BLAS algorithm.",
            },
        )
    except BaseException as error:
        write(
            args.output / "failed.json",
            {
                "status": "failed",
                "error": str(error),
                "preference_restored": torch.backends.cuda.preferred_blas_library() == before,
                "actual_preference": str(torch.backends.cuda.preferred_blas_library()),
            },
        )
        raise


if __name__ == "__main__":
    main()
