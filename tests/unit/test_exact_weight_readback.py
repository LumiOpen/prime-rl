"""Complete CPU weight populations, including differences missed by scalar samples."""

import json
import threading
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from prime_rl.utils import exact_weight_readback as readback


@pytest.fixture
def weights(tmp_path):
    config = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "vocab_size": 19,
        "tie_word_embeddings": False,
        "torch_dtype": "float32",
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    tensors = {
        name: (torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(shape) % 16 + 1) / 8
        for name, shape in readback.qwen3_schema(config).items()
    }
    save_file(tensors, tmp_path / "model.safetensors")
    return tmp_path, tensors


def compare(weights, **kwargs):
    path, tensors = weights
    return readback.compare_weights(path, tensors, scope="post_update_fp32", padding={}, chunk_bytes=128, **kwargs)


def test_all_names_elements_hashes_and_chunk_bounds(weights):
    report = compare(weights)
    assert report["status"] == "passed" and report["scope"] == "post_update_fp32"
    assert report["tensor_count"] == len(weights[1]) == 25
    assert report["elements"] == sum(value.numel() for value in weights[1].values())
    assert report["fp32_bytes"] == report["elements"] * 4
    assert all(
        row["expected_fp32_sha256"] == row["resident_fp32_sha256"] == row["source_sha256"] for row in report["tensors"]
    )


def test_sub_bf16_difference_outside_previous_seventeen_samples(weights):
    tensor = weights[1]["model.embed_tokens.weight"]
    index = next(i for i in range(tensor.numel()) if i not in {j * (tensor.numel() - 1) // 16 for j in range(17)})
    original = tensor.flatten()[index].clone()
    tensor.flatten()[index] += 2**-20
    assert tensor.flatten()[index].bfloat16() == original.bfloat16()
    with pytest.raises(ValueError, match="FP32 bytes differ"):
        compare(weights)


def test_parent_bf16_exact_upcast_is_separate_scope(weights):
    path, tensors = weights
    save_file({name: value.bfloat16() for name, value in tensors.items()}, path / "model.safetensors")
    report = readback.compare_weights(path, tensors, scope="released_parent_upcast", padding={})
    assert {row["source_dtype"] for row in report["tensors"]} == {"BF16"}
    with pytest.raises(ValueError, match="source dtype"):
        compare(weights)


@pytest.mark.parametrize("change", ["missing_source", "missing_resident", "renamed_source", "extra_resident"])
def test_exact_name_population(weights, change):
    path, tensors = weights
    source = {name: value.clone() for name, value in tensors.items()}
    name = "model.layers.0.self_attn.q_proj.weight"
    if change == "missing_source":
        source.pop(name)
    elif change == "missing_resident":
        tensors.pop(name)
    elif change == "renamed_source":
        source[name + ".typo"] = source.pop(name)
    else:
        tensors["unexpected"] = torch.ones(1)
    save_file(source, path / "model.safetensors")
    with pytest.raises(ValueError, match="population|unexpected"):
        compare(weights)


def test_missing_tensor_in_both_populations_is_not_accepted(weights):
    path, tensors = weights
    tensors.pop("model.layers.1.mlp.down_proj.weight")
    save_file(tensors, path / "model.safetensors")
    with pytest.raises(ValueError, match="population"):
        compare(weights)


@pytest.mark.parametrize("corruption", [None, "nonzero", "negative_zero", "unrecognized", "wrong_rows"])
def test_explicit_vocab_padding(weights, corruption):
    path, tensors = weights
    name = "lm_head.weight"
    tensors[name] = torch.cat([tensors[name], torch.zeros(3, 8)])
    padding = {name: 3}
    if corruption == "nonzero":
        tensors[name][-1, -1] = 2**-20
    elif corruption == "negative_zero":
        tensors[name][-1, -1] = -0.0
    elif corruption == "unrecognized":
        padding = {"model.norm.weight": 3}
    elif corruption == "wrong_rows":
        padding[name] = 2
    if corruption is None:
        report = readback.compare_weights(path, tensors, scope="post_update_fp32", padding=padding, chunk_bytes=128)
        assert report["padding_bytes"] == 3 * 8 * 4
    else:
        with pytest.raises(ValueError, match="padding|shape"):
            readback.compare_weights(path, tensors, scope="post_update_fp32", padding=padding)


@pytest.mark.parametrize("value", [float("inf"), float("nan"), -0.0])
def test_byte_identity_and_finiteness(weights, value):
    path, tensors = weights
    name = "model.norm.weight"
    tensors[name][0] = 0.0
    save_file(tensors, path / "model.safetensors")
    tensors[name][0] = value
    with pytest.raises(ValueError, match="nonfinite|FP32 bytes differ"):
        compare(weights)


def test_metadata_does_not_allow_a_bf16_roundtrip(weights):
    path, _ = weights
    config = json.loads((path / "config.json").read_text())
    config["dtype"] = "bfloat16"
    (path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="metadata"):
        compare(weights)


def test_native_broadcast_without_invented_config(weights):
    path, tensors = weights
    config = json.loads((path / "config.json").read_text())
    (path / "config.json").unlink()
    (path / "STABLE").touch()
    report = readback.compare_weights(
        path,
        tensors,
        scope="post_update_fp32",
        padding={},
        artifact_kind="filesystem_broadcast",
        model_config=config,
    )
    assert report["artifact_kind"] == "filesystem_broadcast"
    assert report["comparison_dtype"] == "float32"
    assert "config.json" not in report["checkpoint"]["files"]
    with pytest.raises(ValueError, match="runtime model schema"):
        readback.compare_weights(
            path,
            tensors,
            scope="post_update_fp32",
            padding={},
            artifact_kind="filesystem_broadcast",
        )


@pytest.mark.parametrize("mutation", ["owner", "generation", "incomplete", "physical", "parent_scope"])
def test_load_identity_and_parent_scope_cannot_be_reused(mutation):
    expected = {"owner": "engine", "generation": 1, "complete": True, "checkpoint_sha256": "a" * 64}
    before, physical, scope = dict(expected), {"generation": 1, "complete": True}, "post_update_fp32"
    if mutation == "owner":
        before["owner"] = "another engine"
    elif mutation == "generation":
        before["generation"] = 2
    elif mutation == "incomplete":
        before["complete"] = False
    elif mutation == "physical":
        physical["generation"] = 3
    else:
        scope = "released_parent_upcast"
    with pytest.raises(ValueError, match="state|generation|physical load"):
        readback.validate_load_binding(before, expected, physical, scope)


def test_chunk_iteration_detects_inplace_change(weights, monkeypatch):
    original = readback.raw_bytes
    count = 0

    def change_after_scan(tensor):
        nonlocal count
        count += 1
        if count == 12:
            weights[1]["lm_head.weight"][0, 0] += 2**-20
        return original(tensor)

    monkeypatch.setattr(readback, "raw_bytes", change_after_scan)
    with pytest.raises(ValueError, match="changed|differs"):
        compare(weights)


def test_source_identity_changes_during_scan(weights, monkeypatch):
    original = readback.raw_bytes
    changed = False

    def change_metadata(tensor):
        nonlocal changed
        if not changed:
            changed = True
            path = weights[0] / "config.json"
            path.write_text(path.read_text() + "\n")
        return original(tensor)

    monkeypatch.setattr(readback, "raw_bytes", change_metadata)
    with pytest.raises(ValueError, match="checkpoint changed"):
        compare(weights)


def test_failed_physical_load_is_never_complete_and_generation_is_monotonic():
    worker = SimpleNamespace()
    with pytest.raises(RuntimeError, match="partial"):
        with readback.physical_reload(worker):
            assert worker._prime_physical_load == {"generation": 1, "complete": False}
            raise RuntimeError("partial load")
    assert worker._prime_physical_load == {"generation": 1, "complete": False}
    with readback.physical_reload(worker):
        assert worker._prime_physical_load == {"generation": 2, "complete": False}
    assert worker._prime_physical_load == {"generation": 2, "complete": True}


def test_readback_lock_excludes_a_physical_load():
    worker = SimpleNamespace()
    entered = threading.Event()
    finished = threading.Event()

    def load():
        entered.set()
        with readback.physical_reload(worker):
            finished.set()

    with readback.weight_lock(worker):
        thread = threading.Thread(target=load)
        thread.start()
        assert entered.wait(1)
        assert not finished.wait(0.02)
        assert not hasattr(worker, "_prime_physical_load")
    thread.join(1)
    assert finished.is_set() and not thread.is_alive()
