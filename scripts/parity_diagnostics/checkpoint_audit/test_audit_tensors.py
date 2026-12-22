import json
import pickle
import subprocess
import sys
import tomllib
from pathlib import Path

import audit_tensors
import pytest
import tomli_w
import torch
from safetensors.torch import save_file
from torch.distributed.checkpoint import save
from torch.distributed.checkpoint.metadata import ChunkStorageMetadata, MetadataIndex
from torch.distributed.checkpoint.state_dict import get_state_dict


@pytest.mark.parametrize("resumed", [False, True])
@pytest.mark.parametrize("effective", [False, True])
def test_warmup_final_artifacts_and_standalone_recovery_cli(tmp_path, resumed, effective):
    from test_inspect_optimizer import checkpoint, recovery_manifest
    from torch.distributed.checkpoint import FileSystemReader, load

    target, config = checkpoint(tmp_path, steps=8, warmup=10, resume_step=3 if resumed else None)
    document = tomllib.loads(config.read_text())
    document["trainer"]["model"] = {"impl": "hf", "optimization_dtype": "float32", "compute_dtype": "bfloat16"}
    document["trainer"]["ckpt"]["resume_step"] = "None"
    document["trainer"]["ckpt"]["weights"] = {"save_format": "safetensors", "save_adapter_separately": False}
    config.write_text(tomli_w.dumps(document))
    manifest = recovery_manifest(tmp_path, config) if resumed else None
    if effective:
        document["trainer"]["model"]["lora"] = "None"
        config.write_text(tomli_w.dumps(document))
        manifest = recovery_manifest(tmp_path, config) if resumed else None
        config.write_text(tomli_w.dumps(document["trainer"]))
    metadata = FileSystemReader(target).read_metadata()
    state = {"app": {"model": {name.removeprefix("app.model."): torch.empty(spec.size, dtype=spec.properties.dtype)
                               for name, spec in metadata.state_dict_metadata.items() if name.startswith("app.model.")}}}
    load(state, checkpoint_id=target)
    export = tmp_path / "weights/step_8"
    export.mkdir(parents=True)
    save_file({name: value.to(torch.bfloat16) for name, value in state["app"]["model"].items()},
              export / "model.safetensors")
    (export / "STABLE").touch()
    (export / "config.json").write_text(json.dumps({"tie_word_embeddings": False}))
    output = tmp_path / "audit"
    argv = [sys.executable, str(Path(audit_tensors.__file__)), "--checkpoint", str(target), "--export", str(export),
            "--config", str(config), "--output", str(output)]
    if manifest:
        argv += ["--recovery-manifest", str(manifest)]
    result = subprocess.run(argv, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "passed"
    counters = report["optimizer_counters"]
    assert counters["absolute_final_step"] == counters["all_optimizer_counters_equal"] == 8
    assert counters["declared_initial_step"] == (3 if resumed else None)
    assert counters["scheduler"]["warmup_steps"] == 10
    assert report["export_dtype"] == "bfloat16"
    assert report["all_saved_model_tensors_have_optimizer_state"] is True
    assert report["counts"]["model_tensors"] == 2 and report["counts"]["moment_tensors"] == 4


@pytest.mark.parametrize("lora", [{}, False, {"rank": 8}])
def test_explicit_lora_config_is_not_treated_as_null(tmp_path, lora):
    checkpoint, export, config = fixture(tmp_path)
    document = tomllib.loads(config.read_text())
    document["trainer"]["model"]["lora"] = lora
    config.write_text(tomli_w.dumps(document))
    with pytest.raises(ValueError, match="LoRA conversion"):
        audit_tensors.audit(checkpoint, export, config, lambda row: None)


def fixture(
    tmp_path, change_state=lambda app: None, change_export=lambda values: None, sharded=False, distributed=False
):
    torch.manual_seed(1)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-7)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=7, eta_min=1.5e-7)
    for _ in range(7):
        model(torch.ones(1, 3)).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
    weights, optimizers = get_state_dict(model, [optimizer])
    exported = {key: value.to(torch.bfloat16).clone() for key, value in weights.items()}
    app = {"model": weights, "optimizers": optimizers, "scheduler": scheduler.state_dict(), "progress": {"step": 7}}
    change_state(app)
    change_export(exported)
    if distributed:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        mesh = init_device_mesh("cpu", (torch.distributed.get_world_size(),))
        for name, value in app["model"].items():
            app["model"][name] = distribute_tensor(value, mesh, [Shard(0)])
        for state in app["optimizers"]["state"].values():
            for name in ("exp_avg", "exp_avg_sq"):
                state[name] = distribute_tensor(state[name], mesh, [Shard(0)])
    checkpoint = tmp_path / "checkpoints/step_7/trainer"
    save({"app": app}, checkpoint_id=checkpoint)
    export = tmp_path / "weights/step_7"
    config = tmp_path / "rl.toml"
    if distributed and torch.distributed.get_rank() != 0:
        return checkpoint, export, config
    export.mkdir(parents=True)
    if sharded:
        mapping = {}
        for index, (name, value) in enumerate(exported.items(), 1):
            filename = f"model-{index:05d}-of-{len(exported):05d}.safetensors"
            save_file({name: value}, export / filename)
            mapping[name] = filename
        (export / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    else:
        save_file(exported, export / "model.safetensors")
    (export / "STABLE").touch()
    (export / "config.json").write_text(json.dumps({"tie_word_embeddings": False, "model_type": "cpu-fixture"}))
    config.write_text("""max_steps = 7
[trainer]
max_steps = 7
[trainer.model]
impl = "hf"
optimization_dtype = "float32"
[trainer.optim]
type = "adamw"
lr = 4e-7
[trainer.ckpt]
weights_only = false
[trainer.ckpt.weights]
save_format = "safetensors"
save_adapter_separately = false
[trainer.scheduler]
type = "cosine"
warmup_steps = 0
min_lr = 1.5e-7
""")
    return checkpoint, export, config


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("standalone", [False, True])
def test_real_dcp_exact_export_complete_moments_and_selective_reads(tmp_path, monkeypatch, sharded, standalone):
    checkpoint, export, config = fixture(tmp_path, sharded=sharded)
    if standalone:
        config.write_text(tomli_w.dumps(tomllib.loads(config.read_text())["trainer"]))
    read_keys = []
    original = audit_tensors.load_one

    def observed(*args):
        read_keys.append(args[2])
        return original(*args)

    monkeypatch.setattr(audit_tensors, "load_one", observed)
    rows = []
    report = audit_tensors.audit(checkpoint, export, config, rows.append)
    assert report["status"] == "passed"
    assert report["counts"] == {"model_tensors": 2, "model_elements": 8, "moment_tensors": 4, "moment_elements": 16}
    assert len(read_keys) == len(set(read_keys)) == len(rows) == 6
    assert all(name.startswith(("app.model.", "app.optimizers.state.")) for name in read_keys)
    assert all(row["passed"] for row in rows)
    assert all(row["comparison"] == "exact_contiguous_bytes_after_native_bfloat16_cast" for row in rows if "hf" in row)
    assert report["release_eligible"] is report["descendant_reuse_allowed"] is False


@pytest.mark.parametrize("fault", ["model_nan", "model_inf", "exp_avg_nan", "exp_avg_sq_inf", "cast_overflow"])
def test_nonfinite_model_moments_and_casts_fail(tmp_path, fault):
    def change(app):
        if fault.startswith("model_"):
            app["model"]["weight"][0, 0] = float(fault.removeprefix("model_"))
        elif fault == "cast_overflow":
            app["model"]["weight"][0, 0] = torch.finfo(torch.float32).max
        else:
            key, value = fault.rsplit("_", 1)
            app["optimizers"]["state"]["weight"][key][0, 0] = float(value)

    checkpoint, export, config = fixture(tmp_path, change_state=change)
    rows = []
    report = audit_tensors.audit(checkpoint, export, config, rows.append)
    assert report["status"] == "failed"
    assert report["failed_tensors"]
    assert len(rows) == 6


def test_signed_zero_is_a_real_byte_difference(tmp_path):
    def change(app):
        app["model"]["weight"][0, 0] = -0.0

    def hf(values):
        values["weight"][0, 0] = 0.0

    args = fixture(tmp_path, change_state=change, change_export=hf)
    rows = []
    report = audit_tensors.audit(*args, rows.append)
    row = next(row for row in rows if row["key"] == "app.model.weight")
    assert row["different_bytes"] == 1
    assert report["status"] == "failed"


@pytest.mark.parametrize("fault", ["wrong_value", "hf_nan", "missing_key", "extra_key", "wrong_shape", "wrong_dtype"])
def test_bad_hf_payload_refused(tmp_path, fault):
    def change(values):
        if fault == "wrong_value":
            values["weight"][0, 0] += 1
        elif fault == "hf_nan":
            values["weight"][0, 0] = float("nan")
        elif fault == "missing_key":
            del values["bias"]
        elif fault == "extra_key":
            values["extra"] = torch.ones(1, dtype=torch.bfloat16)
        elif fault == "wrong_shape":
            values["weight"] = values["weight"].flatten()
        else:
            values["weight"] = values["weight"].float()

    args = fixture(tmp_path, change_export=change)
    if fault in {"wrong_value", "hf_nan"}:
        assert audit_tensors.audit(*args, lambda row: None)["status"] == "failed"
    else:
        with pytest.raises(ValueError):
            audit_tensors.audit(*args, lambda row: None)


@pytest.mark.parametrize("fault", ["missing_moment", "extra_moment", "moment_shape", "moment_dtype", "foreign_tensor"])
def test_unexpected_dcp_state_refused(tmp_path, fault):
    def change(app):
        state = app["optimizers"]["state"]["weight"]
        if fault == "missing_moment":
            del state["exp_avg"]
        elif fault == "extra_moment":
            state["max_exp_avg_sq"] = state["exp_avg_sq"].clone()
        elif fault == "moment_shape":
            state["exp_avg"] = state["exp_avg"].flatten()
        elif fault == "moment_dtype":
            state["exp_avg"] = state["exp_avg"].bfloat16()
        else:
            app["foreign"] = torch.ones(1)

    args = fixture(tmp_path, change_state=change)
    with pytest.raises(ValueError):
        audit_tensors.audit(*args, lambda row: None)


@pytest.mark.parametrize(
    "fault", ["missing_stable", "tied_weights", "wrong_index", "missing_shard", "duplicate_tensor"]
)
def test_hf_artifact_layout_refused(tmp_path, fault):
    checkpoint, export, config = fixture(tmp_path, sharded=True)
    if fault == "missing_stable":
        (export / "STABLE").unlink()
    elif fault == "tied_weights":
        (export / "config.json").write_text('{"tie_word_embeddings":true}')
    elif fault == "wrong_index":
        (export / "model.safetensors.index.json").write_text(
            '{"weight_map":{"foreign":"model-00001-of-00002.safetensors","bias":"model-00002-of-00002.safetensors"}}'
        )
    elif fault == "missing_shard":
        next(export.glob("*.safetensors")).unlink()
    else:
        save_file({"weight": torch.zeros(2, 3, dtype=torch.bfloat16)}, export / "model-00002-of-00002.safetensors")
    with pytest.raises(ValueError):
        audit_tensors.audit(checkpoint, export, config, lambda row: None)


def test_changed_inputs_detected_after_tensor_read(tmp_path):
    checkpoint, export, config = fixture(tmp_path)
    changed = False

    def emit(row):
        nonlocal changed
        if not changed:
            with (export / "config.json").open("a") as stream:
                stream.write("\n")
            changed = True

    with pytest.raises(ValueError, match="changed during audit"):
        audit_tensors.audit(checkpoint, export, config, emit)


def test_failed_cli_preserves_complete_tensor_records(tmp_path):
    def change(app):
        app["optimizers"]["state"]["weight"]["exp_avg"][0, 0] = float("nan")

    checkpoint, export, config = fixture(tmp_path, change_state=change)
    output = tmp_path / "audit"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(Path(audit_tensors.__file__)),
            "--checkpoint",
            str(checkpoint),
            "--export",
            str(export),
            "--config",
            str(config),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1, result.stderr
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "failed"
    assert report["failed_tensors"] == ["app.optimizers.state.weight.exp_avg"]
    assert len((output / "tensor-records.jsonl").read_text().splitlines()) == 6


def test_actual_two_rank_cpu_dcp_reconstructs_exact_hf_export(tmp_path):
    worker = Path(__file__).with_name("cpu_sharded_dcp_fixture.py")
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            str(worker),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    checkpoint = tmp_path / "checkpoints/step_7/trainer"
    metadata = audit_tensors.FileSystemReader(checkpoint).read_metadata()
    assert len(metadata.state_dict_metadata["app.model.weight"].chunks) == 2
    rows = []
    report = audit_tensors.audit(checkpoint, tmp_path / "weights/step_7", tmp_path / "rl.toml", rows.append)
    assert report["status"] == "passed"
    assert len(rows) == 6 and all(row["passed"] for row in rows)


def test_native_corrupt_moment_error_retains_failed_report(tmp_path):
    checkpoint, export, config = fixture(tmp_path)
    metadata = audit_tensors.FileSystemReader(checkpoint).read_metadata()
    storage = next(
        info for index, info in metadata.storage_data.items() if index.fqn == "app.optimizers.state.weight.exp_avg"
    )
    with (checkpoint / storage.relative_path).open("r+b") as stream:
        stream.seek(storage.offset)
        stream.write(b"\x00" * storage.length)
    output = tmp_path / "audit-corrupt"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(Path(audit_tensors.__file__)),
            "--checkpoint",
            str(checkpoint),
            "--export",
            str(export),
            "--config",
            str(config),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1, result.stderr
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "failed"
    assert report["error_type"] == "CheckpointException"
    assert report["completed_tensor_records"] == 4
    assert len((output / "tensor-records.jsonl").read_text().splitlines()) == 4


@pytest.mark.parametrize(
    "key",
    [
        "app.model.weight",
        "app.optimizers.state.weight.exp_avg",
        "app.optimizers.state.weight.exp_avg_sq",
        "app.optimizers.state.weight.step",
    ],
)
def test_real_dcp_missing_all_chunk_and_storage_records_refused(tmp_path, key):
    args = fixture(tmp_path)
    checkpoint = args[0]
    metadata = audit_tensors.FileSystemReader(checkpoint).read_metadata()
    metadata.state_dict_metadata[key].chunks.clear()
    metadata.storage_data = {index: value for index, value in metadata.storage_data.items() if index.fqn != key}
    (checkpoint / ".metadata").write_bytes(pickle.dumps(metadata))
    with pytest.raises(ValueError):
        audit_tensors.audit(*args, lambda row: None)


@pytest.mark.parametrize(
    "fault",
    [
        "no_chunks",
        "hole",
        "overlap",
        "out_of_bounds",
        "duplicate",
        "dimensions",
        "missing_storage",
        "extra_storage",
        "wrong_offset",
        "missing_offset",
    ],
)
def test_real_dcp_malformed_chunk_geometry_or_storage_refused(tmp_path, fault):
    args = fixture(tmp_path)
    checkpoint = args[0]
    metadata = audit_tensors.FileSystemReader(checkpoint).read_metadata()
    key = "app.optimizers.state.weight.exp_avg"
    spec = metadata.state_dict_metadata[key]
    index, storage = next((index, value) for index, value in metadata.storage_data.items() if index.fqn == key)
    if fault == "no_chunks":
        spec.chunks.clear()
    elif fault == "hole":
        spec.chunks[0].sizes = torch.Size([1, 3])
    elif fault == "overlap":
        spec.chunks = [
            ChunkStorageMetadata(torch.Size([0, 0]), torch.Size([2, 2])),
            ChunkStorageMetadata(torch.Size([1, 1]), torch.Size([1, 2])),
        ]
        metadata.storage_data[MetadataIndex(key, [1, 1])] = storage
    elif fault == "out_of_bounds":
        spec.chunks[0].sizes = torch.Size([3, 3])
    elif fault == "duplicate":
        spec.chunks.append(spec.chunks[0])
    elif fault == "dimensions":
        spec.chunks[0].sizes = torch.Size([6])
        spec.chunks[0].offsets = torch.Size([0])
    elif fault == "missing_storage":
        del metadata.storage_data[index]
    elif fault == "extra_storage":
        metadata.storage_data[MetadataIndex(key, [1, 0])] = storage
    else:
        del metadata.storage_data[index]
        metadata.storage_data[MetadataIndex(key, [1, 0] if fault == "wrong_offset" else None)] = storage
    (checkpoint / ".metadata").write_bytes(pickle.dumps(metadata))
    with pytest.raises(ValueError):
        audit_tensors.audit(*args, lambda row: None)
