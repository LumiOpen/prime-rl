"""FP32 exports must preserve saved updates, not just BF16-rounded weights."""

import json

import audit_tensors
import pytest
import torch
from safetensors.torch import save_file
from test_audit_tensors import fixture


def fp32_fixture(tmp_path, declaration='"float32"', change_state=lambda app: None):
    checkpoint, export, config = fixture(tmp_path, change_state=change_state)
    if declaration is not None:
        config.write_text(
            config.read_text().replace("[trainer.model]\n", f"[trainer.model]\ncompute_dtype = {declaration}\n")
        )
    metadata = audit_tensors.FileSystemReader(checkpoint).read_metadata()
    weights = {
        key.removeprefix(audit_tensors.MODEL): audit_tensors.load_one(checkpoint, metadata, key)
        for key in metadata.state_dict_metadata
        if key.startswith(audit_tensors.MODEL)
    }
    save_file(weights, export / "model.safetensors")
    export_config = json.loads((export / "config.json").read_text())
    export_config["dtype"] = "float32"
    (export / "config.json").write_text(json.dumps(export_config))
    return checkpoint, export, config, weights


def test_explicit_fp32_export_matches_actual_dcp_bytes(tmp_path):
    checkpoint, export, config, weights = fp32_fixture(tmp_path)
    assert any(not torch.equal(value, value.bfloat16().float()) for value in weights.values())
    rows = []
    report = audit_tensors.audit(checkpoint, export, config, rows.append)
    assert report["status"] == "passed"
    assert report["export_dtype"] == "float32"
    assert report["export_policy"] == "trainer.model.compute_dtype; absent means bfloat16"
    assert report["release_eligible"] is report["descendant_reuse_allowed"] is False
    assert len(rows) == 6 and all(row["passed"] for row in rows)
    assert all(row["comparison"] == "exact_contiguous_bytes_native_float32" for row in rows if "hf" in row)


@pytest.mark.parametrize("declaration", [None, '"bfloat16"'])
def test_fp32_export_requires_explicit_declaration(tmp_path, declaration):
    checkpoint, export, config, _ = fp32_fixture(tmp_path, declaration)
    with pytest.raises(ValueError, match="HF dtype differs"):
        audit_tensors.audit(checkpoint, export, config, lambda row: None)


def test_declared_fp32_refuses_bf16_export(tmp_path):
    checkpoint, export, config, weights = fp32_fixture(tmp_path)
    save_file({name: value.bfloat16() for name, value in weights.items()}, export / "model.safetensors")
    with pytest.raises(ValueError, match="HF dtype differs"):
        audit_tensors.audit(checkpoint, export, config, lambda row: None)


@pytest.mark.parametrize("fault", ["bf16_roundtrip", "sub_bf16_update", "signed_zero", "nan", "inf"])
def test_fp32_precision_corruption_retains_failed_tensor(tmp_path, fault):
    def change(app):
        if fault == "signed_zero":
            app["model"]["weight"][0, 0] = -0.0

    checkpoint, export, config, weights = fp32_fixture(tmp_path, change_state=change)
    if fault == "bf16_roundtrip":
        weights = {name: value.bfloat16().float() for name, value in weights.items()}
    elif fault == "sub_bf16_update":
        before = weights["weight"][0, 0].clone()
        weights["weight"][0, 0] = torch.nextafter(before, torch.tensor(float("inf")))
        assert weights["weight"][0, 0] != before
        assert weights["weight"][0, 0].bfloat16() == before.bfloat16()
    elif fault == "signed_zero":
        weights["weight"][0, 0] = 0.0
    else:
        weights["weight"][0, 0] = float(fault)
    save_file(weights, export / "model.safetensors")
    rows = []
    report = audit_tensors.audit(checkpoint, export, config, rows.append)
    assert report["status"] == "failed"
    assert "app.model.weight" in report["failed_tensors"]
    row = next(row for row in rows if row["key"] == "app.model.weight")
    assert row["different_bytes"] > 0
    assert len(rows) == 6


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf")])
def test_matching_nonfinite_fp32_model_and_export_still_fail(tmp_path, nonfinite):
    def change(app):
        app["model"]["weight"][0, 0] = nonfinite

    checkpoint, export, config, _ = fp32_fixture(tmp_path, change_state=change)
    rows = []
    report = audit_tensors.audit(checkpoint, export, config, rows.append)
    assert report["status"] == "failed"
    row = next(row for row in rows if row["key"] == "app.model.weight")
    assert row["equal"] and row["dcp"]["nonfinite_elements"] == row["hf"]["nonfinite_elements"] == 1
    assert not row["passed"]


@pytest.mark.parametrize("declaration", ['"float16"', '"FLOAT32"', "32", "true", "[]", '{dtype = "float32"}'])
def test_malformed_or_unsupported_compute_dtype_refused(tmp_path, declaration):
    checkpoint, export, config, _ = fp32_fixture(tmp_path, declaration)
    with pytest.raises(ValueError, match="Unsupported authored compute/export dtype"):
        audit_tensors.audit(checkpoint, export, config, lambda row: None)


def test_explicit_bf16_keeps_native_cast_contract(tmp_path):
    checkpoint, export, config = fixture(tmp_path)
    config.write_text(config.read_text().replace("[trainer.model]\n", '[trainer.model]\ncompute_dtype = "bfloat16"\n'))
    report = audit_tensors.audit(checkpoint, export, config, lambda row: None)
    assert report["status"] == "passed" and report["export_dtype"] == "bfloat16"


@pytest.mark.parametrize(
    "fields,accepted",
    [
        ({"dtype": "float32"}, True),
        ({"torch_dtype": "float32"}, True),
        ({"dtype": "float32", "torch_dtype": "float32"}, True),
        ({}, False),
        ({"dtype": "bfloat16"}, False),
        ({"dtype": "float32", "torch_dtype": "bfloat16"}, False),
        ({"dtype": None}, False),
    ],
)
def test_fp32_export_metadata_must_preserve_auto_reload_precision(tmp_path, fields, accepted):
    checkpoint, export, config, _ = fp32_fixture(tmp_path)
    (export / "config.json").write_text(json.dumps({"tie_word_embeddings": False, **fields}))
    if accepted:
        assert audit_tensors.audit(checkpoint, export, config, lambda row: None)["status"] == "passed"
    else:
        with pytest.raises(ValueError, match="metadata must explicitly declare float32"):
            audit_tensors.audit(checkpoint, export, config, lambda row: None)
