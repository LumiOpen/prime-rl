import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from prime_rl.utils.linear_operand_probe import (
    LinearOperandObserver,
    bf16_reduction_diagnostic,
    linear_runtime_controls,
    observe_terminals,
)


def test_endpoint_observation_preserves_outputs_gradients_and_rng():
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4).requires_grad_()
    weight = torch.arange(20, dtype=torch.float32).reshape(5, 4).requires_grad_()
    original = torch.nn.functional.linear
    expected = original(x, weight)
    expected_grads = torch.autograd.grad(expected.sum(), (x, weight))
    rng = torch.random.get_rng_state().clone()
    with observe_terminals(x, weight, None) as calls:
        output = torch.nn.functional.linear(x, weight)
    assert torch.nn.functional.linear is original
    assert torch.equal(output, expected)
    assert all(torch.equal(a, b) for a, b in zip(torch.autograd.grad(output.sum(), (x, weight)), expected_grads))
    assert torch.equal(rng, torch.random.get_rng_state())
    assert [item["name"] for item in calls] == ["torch.nn.functional.linear"]


def test_endpoint_observation_restores_after_failure():
    x, weight = torch.zeros(2, 4), torch.zeros(5, 4)
    original = torch.nn.functional.linear
    with pytest.raises(RuntimeError, match="operator failed"):
        with observe_terminals(x, weight, None):
            raise RuntimeError("operator failed")
    assert torch.nn.functional.linear is original
    incompatible = torch.zeros(5, 3)
    with pytest.raises(RuntimeError):
        with observe_terminals(x, incompatible, None):
            torch.nn.functional.linear(x, incompatible)
    assert torch.nn.functional.linear is original


def test_nested_tgemm_route_is_observed_without_rewriting_operands():
    def mm(x, weight, bias=None):
        return torch.nn.functional.linear(x.reshape(-1, 4), weight, bias).reshape(1, 2, 5)

    endpoint = SimpleNamespace(mm=mm)
    x, weight = torch.ones(1, 2, 4), torch.ones(5, 4)
    with observe_terminals(x, weight, None, tgemm=endpoint) as calls:
        output = endpoint.mm(x, weight)
    assert endpoint.mm is mm
    assert output.shape == (1, 2, 5)
    assert [item["name"] for item in calls] == ["aiter.tuned_gemm.tgemm.mm", "torch.nn.functional.linear"]


def test_bf16_replay_intervention_restores_even_after_failure():
    original = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    with pytest.raises(RuntimeError):
        with bf16_reduction_diagnostic(True) as record:
            assert record["diagnostic_intervention"] and record["during"] is False
            assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False
            raise RuntimeError("failed replay")
    assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction == original


def test_linear_runtime_observation_preserves_controls(monkeypatch):
    before = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    monkeypatch.setenv("TORCH_BLAS_PREFER_HIPBLASLT", "0")
    observed = linear_runtime_controls()
    assert observed["environment"]["TORCH_BLAS_PREFER_HIPBLASLT"] == "0"
    assert observed["torch"] == torch.__version__
    assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction == before


class LinearMethod:
    def apply(self, layer, x, bias=None):
        return torch.nn.functional.linear(x, layer.weight, bias)


def test_full_capture_joins_context_and_retains_resident_weights_once(tmp_path):
    # Small row count with real full projection width; this is a CPU contract fixture.
    torch.set_num_threads(1)
    modules = {
        name: SimpleNamespace(quant_method=LinearMethod(), weight=torch.zeros(4096, 4096, dtype=torch.bfloat16))
        for name in ("q_proj", "o_proj")
    }
    x = torch.ones(1, 2, 4096, dtype=torch.bfloat16)
    hidden = SimpleNamespace(
        active={"input_ids": torch.tensor([1, 2]), "positions": torch.tensor([0, 1])},
        active_context={"case_id": "cpu-contract", "forward_start_receipt": "fixture"},
        identity={"generation": 1, "checkpoint": "fixture"},
    )
    observer = LinearOperandObserver(
        modules, hidden, tmp_path / "operands", terminal_context=lambda: (None, {"cpu_fixture": True})
    )
    try:
        for _ in range(2):
            for module in modules.values():
                assert torch.equal(module.quant_method.apply(module, x), torch.zeros_like(x))
    finally:
        closed = observer.close()
    assert closed["closed"] and closed["records"] == 4
    assert all("apply" not in vars(module.quant_method) for module in modules.values())
    assert len(list((tmp_path / "operands").glob("resident-*.safetensors"))) == 2
    records = [json.loads(path.read_text()) for path in (tmp_path / "operands").glob("operand-*.json")]
    assert all(record["forward_context"] == hidden.active_context for record in records)
    tensors = load_file(tmp_path / "operands" / records[0]["tensor_file"])
    assert torch.equal(tensors["input"], x)
    assert torch.equal(tensors["input_ids"], hidden.active["input_ids"])


def test_absent_forward_context_is_rejected_and_wrapper_closes(tmp_path):
    modules = {name: SimpleNamespace(quant_method=LinearMethod()) for name in ("q_proj", "o_proj")}
    hidden = SimpleNamespace(active=None, active_context=None)
    observer = LinearOperandObserver(modules, hidden, tmp_path / "operands")
    try:
        with pytest.raises(ValueError, match="forward context"):
            modules["q_proj"].quant_method.apply(modules["q_proj"], torch.zeros(1))
    finally:
        observer.close()
    assert all("apply" not in vars(module.quant_method) for module in modules.values())


def test_replay_metrics_preserve_nonfinite_evidence_and_exact_difference():
    script = Path(__file__).resolve().parents[2] / "scripts/parity_diagnostics/replay_linear_operands.py"
    compare = runpy.run_path(str(script))["metrics"]
    report = compare(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.25]))
    assert report["different_elements"] == 1 and report["max_abs"] == 0.25
    bad = compare(torch.tensor([float("nan"), float("inf")]), torch.tensor([0.0, 1.0]))
    assert bad["finite"] is False and bad["left_nonfinite"] == 2 and bad["max_abs"] is None


def test_replay_input_binding_rejects_changed_operand_file(tmp_path):
    import hashlib

    from safetensors.torch import save

    script = Path(__file__).resolve().parents[2] / "scripts/parity_diagnostics/replay_linear_operands.py"
    loader = runpy.run_path(str(script))["load_capture"]
    operand = save({"input": torch.ones(1, 2, 4)})
    resident = save({"weight": torch.ones(4, 4)})
    (tmp_path / "operand.safetensors").write_bytes(operand)
    (tmp_path / "resident.safetensors").write_bytes(resident)
    record = {
        "schema_version": 1,
        "kind": "native_linear_operand_capture",
        "qualification": False,
        "forward_context": {"case_id": "fixture"},
        "projection": "q_proj",
        "identity": {"generation": 1},
        "tensor_file": "operand.safetensors",
        "tensor_sha256": hashlib.sha256(operand).hexdigest(),
        "resident_file": "resident.safetensors",
        "resident_sha256": hashlib.sha256(resident).hexdigest(),
    }
    (tmp_path / "operand-000001-q_proj.json").write_text(json.dumps(record))
    assert set(loader(tmp_path, "fixture", "q_proj")[1]) == {"input", "weight"}
    (tmp_path / "operand.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="bytes changed"):
        loader(tmp_path, "fixture", "q_proj")


def test_replay_route_policy_keeps_length_sensitive_routes_as_evidence():
    script = Path(__file__).resolve().parents[2] / "scripts/parity_diagnostics/replay_linear_operands.py"
    validate = runpy.run_path(str(script))["validate_native_route"]
    torch_call = {"name": "torch", "callable": {"pin": "torch-source"}}
    tgemm_call = {"name": "tgemm", "callable": {"pin": "tgemm-source"}}
    full = {
        "selectors": {"terminal_endpoints": {"torch": torch_call["callable"], "tgemm": tgemm_call["callable"]}},
        "terminal_calls": [tgemm_call],
    }
    short = {"terminal_calls": [torch_call]}
    validate([tgemm_call], full, short, operand="full", intervention=False)
    validate([torch_call], full, short, operand="short", intervention=False)
    validate([torch_call], full, short, operand="prefix_of_full", intervention=False)
    validate([torch_call], full, short, operand="full", intervention=True)
    with pytest.raises(ValueError, match="route differs"):
        validate([torch_call], full, short, operand="full", intervention=False)
    with pytest.raises(ValueError, match="implementation differs"):
        validate(
            [{"name": "torch", "callable": {"pin": "changed"}}],
            full,
            short,
            operand="prefix_of_full",
            intervention=False,
        )


def test_close_restores_other_owned_wrapper_after_one_collision(tmp_path):
    modules = {name: SimpleNamespace(quant_method=LinearMethod()) for name in ("q_proj", "o_proj")}
    observer = LinearOperandObserver(modules, SimpleNamespace(), tmp_path / "operands")
    replacement = lambda *args: None
    modules["o_proj"].quant_method.apply = replacement
    with pytest.raises(ValueError, match="replaced"):
        observer.close()
    assert "apply" not in vars(modules["q_proj"].quant_method)
    assert modules["o_proj"].quant_method.apply is replacement


@pytest.mark.parametrize("failure", ["input_mutation", "weight_mutation", "selector_drift", "missing_endpoint"])
def test_capture_rejects_mutation_drift_and_unobserved_endpoint(tmp_path, failure):
    class Method:
        def apply(self, layer, x, bias=None):
            if failure == "input_mutation":
                x.add_(1)
            if failure == "weight_mutation":
                layer.weight[0, 0] += 1
            if failure == "missing_endpoint":
                return x
            return torch.nn.functional.linear(x, layer.weight, bias)

    torch.set_num_threads(1)
    weight = torch.zeros(4096, 4096, dtype=torch.bfloat16)
    modules = {name: SimpleNamespace(quant_method=Method(), weight=weight) for name in ("q_proj", "o_proj")}
    hidden = SimpleNamespace(
        active={"input_ids": torch.tensor([1, 2]), "positions": torch.tensor([0, 1])},
        active_context={"case_id": "fixture"},
        identity={"generation": 1},
    )
    selections = []

    def terminal_context():
        selections.append(True)
        return None, {"fixture": len(selections) if failure == "selector_drift" else 0}

    original = torch.nn.functional.linear
    observer = LinearOperandObserver(modules, hidden, tmp_path / "operands", terminal_context=terminal_context)
    try:
        with pytest.raises(ValueError, match="mutated|selectors changed|No completed"):
            modules["q_proj"].quant_method.apply(modules["q_proj"], torch.zeros(1, 2, 4096, dtype=torch.bfloat16))
    finally:
        observer.close()
    assert torch.nn.functional.linear is original
    assert not list((tmp_path / "operands").glob("operand-*.json"))
