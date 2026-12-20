"""Pure preparation contracts; no distributed execution or numerical qualification."""

import copy
import hashlib
import json
import sys
import tomllib
from pathlib import Path

import pytest
import tomli_w

from prime_rl.utils.component_plan import decode_plan, resolve_plan
from prime_rl.utils.prepare_components import main, prepare
from prime_rl.utils.run_prepared import prepare_run


@pytest.fixture
def documents():
    return {
        "trainer": {
            "max_steps": 4,
            "model": {
                "name": "/models/policy",
                "seq_len": 64,
                "impl": "hf",
                "attn": "flash_attention_2",
                "cp": 1,
                "ep": 1,
                "dp_replicate": 1,
            },
            "weight_broadcast": {"type": "filesystem"},
            "ckpt": {},
            "enable_token_export": True,
        },
        "orchestrator": {
            "max_steps": 4,
            "model": {
                "name": "/models/policy",
                "client": {
                    "base_url": ["http://127.0.0.1:8000/v1"],
                    "weight_update_consistency": "request_drain",
                },
            },
            "seq_len": 64,
            "num_train_workers": 16,
            "batch_size": 32,
            "group_size": 8,
            "renderer": {"name": "default"},
            "train": {"env": [{"id": "reverse-text", "name": "toy"}]},
            "weight_broadcast": {"type": "filesystem"},
            "ckpt": {},
        },
        "inference": {
            "model": {"name": "/models/policy"},
            "parallel": {"tp": 1, "dp": 1},
            "weight_broadcast": {"type": "filesystem"},
            "weight_update_consistency": "request_drain",
        },
        "deployment": {
            "type": "multi_node",
            "num_train_nodes": 2,
            "gpus_per_node": 8,
            "num_infer_nodes": 1,
            "num_infer_replicas": 1,
            "orchestrator_on_inference": True,
        },
    }


def write_inputs(documents, root):
    paths = {}
    for name, document in documents.items():
        paths[name] = root / (name + ".toml")
        paths[name].write_text(tomli_w.dumps(document))
    paths["bindings"] = root / "bindings.json"
    paths["bindings"].write_text("{}")
    return paths


def prepare_documents(documents, tmp_path, *, pin_parent=False):
    paths = write_inputs(documents, tmp_path)
    output = tmp_path / "prepared"
    report = prepare(**paths, output=output, pin_parent=pin_parent)
    files = {name: (output / name).read_bytes() for name in report["files"]}
    return output, report, files


@pytest.mark.parametrize("nodes,gpus", [(1, 1), (1, 3), (2, 8), (3, 5)])
def test_plan_preserves_native_settings_and_odd_worker_counts(documents, nodes, gpus):
    documents["deployment"].update(num_train_nodes=nodes, gpus_per_node=gpus)
    documents["orchestrator"]["num_train_workers"] = nodes * gpus
    before = copy.deepcopy(documents)
    submitted, effective, plan = resolve_plan(documents, Path("/fresh/run"))
    assert documents == before
    assert submitted["trainer"]["model"] == documents["trainer"]["model"]
    assert effective["inference"]["parallel"] == {"tp": 1, "dp": 1}
    assert plan["nodes"] == nodes + 1 and plan["trainer_world_size"] == nodes * gpus
    assert plan["tasks"][-1] == {"task": nodes, "role": "policy_orchestrator", "trainer_ranks": []}
    assert [rank for task in plan["tasks"] for rank in task["trainer_ranks"]] == list(range(nodes * gpus))
    assert effective["trainer"]["model"]["optimization_dtype"] == "float32"
    assert effective["trainer"]["model"]["reduce_dtype"] == "float32"


def test_schema2_retains_exact_controls_and_requires_parent_for_execution(documents, tmp_path):
    output, report, files = prepare_documents(documents, tmp_path)
    assert report["schema_version"] == 2 and report["execution_supported"] is False
    assert report["scope"] == "configuration_only" and report["pending"]
    assert decode_plan(report, files, output) == report["plan"]
    assert not (output / "run").exists()
    with pytest.raises(ValueError, match="--pin-parent"):
        decode_plan(report, files, output, require_parent=True)
    with pytest.raises(ValueError, match="not implemented"):
        prepare_run(output)
    assert not (output / "run-completion.json").exists()
    with pytest.raises(FileExistsError, match="must be new"):
        prepare(**write_inputs(documents, tmp_path), output=output)


def test_parent_inventory_binds_all_local_bytes_without_claiming_execution(documents, tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "model.safetensors").write_bytes(b"synthetic fixture")
    (parent / "config.json").write_text("{}")
    (parent / "tokenizer.json").write_text("{}")
    for name in ("trainer", "orchestrator", "inference"):
        documents[name]["model"]["name"] = str(parent)
    output, report, files = prepare_documents(documents, tmp_path, pin_parent=True)
    assert decode_plan(report, files, output, require_parent=True) == report["plan"]
    inventory = json.loads(files["parent.json"])
    assert set(inventory["files"]) == {"model.safetensors", "config.json", "tokenizer.json"}
    assert inventory["files"]["model.safetensors"]["sha256"] == hashlib.sha256(b"synthetic fixture").hexdigest()


@pytest.mark.parametrize(
    "field,value",
    [
        ("num_train_nodes", 0),
        ("num_train_nodes", True),
        ("num_train_nodes", "2"),
        ("gpus_per_node", -1),
        ("gpus_per_node", 1.5),
        ("num_infer_nodes", 2),
        ("num_infer_replicas", 2),
        ("orchestrator_on_inference", False),
        ("nodes_per_fsdp_group", 1),
        ("type", "single_node"),
        ("roles", []),
    ],
)
def test_unsupported_deployment_rejected(documents, tmp_path, field, value):
    documents["deployment"][field] = value
    with pytest.raises(ValueError):
        prepare_documents(documents, tmp_path)
    assert not (tmp_path / "prepared").exists()


def test_deployment_fields_must_be_authored(documents):
    documents["deployment"].pop("gpus_per_node")
    with pytest.raises(ValueError, match="explicitly"):
        resolve_plan(documents, Path("/fresh/run"))


@pytest.mark.parametrize(
    "role,path,value",
    [
        ("trainer", "model.cp", 2),
        ("trainer", "model.ep", 2),
        ("trainer", "model.dp_replicate", 2),
        ("trainer", "max_concurrent_runs", 2),
        ("trainer", "enable_token_export", False),
        ("trainer", "ckpt.resume_step", -1),
        ("trainer", "ckpt.weights_only", True),
        ("trainer", "ckpt.weights.save_format", "torch"),
        ("trainer", "ckpt.skip_gather_master_weights", True),
        ("trainer", "ckpt.output_dir", "/old"),
        ("trainer", "max_steps", "None"),
        ("orchestrator", "num_train_workers", 15),
        ("orchestrator", "max_steps", 3),
        ("orchestrator", "model.client.weight_update_consistency", "async"),
        ("orchestrator", "model.client.base_url", ["http://remote.invalid:8000/v1"]),
        ("orchestrator", "model.client.base_url", ["http://127.0.0.1:8001/v1"]),
        ("orchestrator", "model.client.base_url", ["http://user@localhost:8000/v1"]),
        ("orchestrator", "model.client.request_drain_timeout_s", 99),
        ("inference", "parallel.tp", 2),
        ("inference", "parallel.dp", 2),
        ("inference", "api_server_count", 2),
        ("inference", "dry_run", True),
        ("inference", "weight_update_consistency", "async"),
        ("inference", "weight_broadcast.type", "nccl"),
        ("inference", "model.name", "/models/other"),
        ("inference", "model.chat_template", "different"),
        ("inference", "vllm_extra.tokenizer", "/models/other-tokenizer"),
        ("inference", "vllm_extra.tensor_parallel_size", 2),
        ("inference", "vllm_extra.model", "/foreign"),
        ("inference", "vllm_extra.load_format", "dummy"),
        ("inference", "output_dir", "/old"),
    ],
)
def test_component_contract_rejects_unsupported_or_conflicting_settings(documents, tmp_path, role, path, value):
    target = documents[role]
    parts = path.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = value
    with pytest.raises(ValueError):
        prepare_documents(documents, tmp_path)
    assert not (tmp_path / "prepared").exists()


@pytest.mark.parametrize("role", ["trainer", "orchestrator", "inference"])
@pytest.mark.parametrize(
    "key", ["PYTHONPATH", "PYTHON_EXEC", "SLURM_PROCID", "ROCR_VISIBLE_DEVICES", "PRIME_RL_OBSERVATION_ID"]
)
def test_authored_environments_cannot_replace_execution_ownership(documents, role, key):
    documents[role]["env_vars"] = {key: "foreign"}
    with pytest.raises(ValueError, match="own runtime"):
        resolve_plan(documents, Path("/fresh/run"))


def test_authored_native_rewrites_are_rejected(documents):
    documents["trainer"]["tokenizer"] = {"name": "None"}
    with pytest.raises(ValueError, match="rewrites"):
        resolve_plan(documents, Path("/fresh/run"))


def test_boolean_coercion_does_not_count_as_authored_preservation(documents):
    documents["inference"]["parallel"]["tp"] = True
    with pytest.raises(ValueError, match="boolean coercion"):
        resolve_plan(documents, Path("/fresh/run"))


def test_native_vllm_extra_owns_raw_logprobs_choice(documents):
    documents["inference"]["vllm_extra"] = {"logprobs_mode": "raw_logprobs"}
    _, effective, _ = resolve_plan(documents, Path("/fresh/run"))
    assert effective["inference"]["vllm_extra"]["logprobs_mode"] == "raw_logprobs"


@pytest.mark.parametrize("preserve", [True, False])
def test_fp32_components_keep_the_native_precision_contract(documents, preserve):
    documents["trainer"]["model"].update(compute_dtype="float32", attn="eager", compile="None")
    documents["trainer"]["matmul_precision"] = "highest"
    documents["inference"].update(preserve_hf_qwen3_ops=preserve, enable_fp32_lm_head=False)
    documents["inference"]["model"].update(dtype="float32", enforce_eager=True)
    documents["inference"]["vllm_extra"] = {"model_impl": "transformers", "attention_backend": "TRITON_ATTN"}
    if not preserve:
        with pytest.raises(ValueError, match="preserved HF"):
            resolve_plan(documents, Path("/fresh/run"))
        return
    _, effective, _ = resolve_plan(documents, Path("/fresh/run"))
    assert effective["trainer"]["model"]["compute_dtype"] == effective["inference"]["model"]["dtype"] == "float32"
    assert (
        effective["trainer"]["model"]["optimization_dtype"]
        == effective["trainer"]["model"]["reduce_dtype"]
        == "float32"
    )


def test_external_teacher_is_not_an_owned_policy_role(documents):
    documents["orchestrator"]["algo"] = {
        "type": "opd",
        "teacher": {"name": "teacher", "base_url": ["http://teacher.invalid:8000/v1"]},
    }
    with pytest.raises(ValueError, match="separate lifecycle"):
        resolve_plan(documents, Path("/fresh/run"))


@pytest.mark.parametrize("fault", ["directory", "digest", "unsafe", "missing_config"])
def test_pure_parent_inventory_validation(documents, tmp_path, fault):
    output, report, files = prepare_documents(documents, tmp_path)
    inventory = {
        "directory": "/models/policy",
        "files": {
            "config.json": {"sha256": "0" * 64, "bytes": 2},
            "model.safetensors": {"sha256": "1" * 64, "bytes": 8},
        },
    }
    if fault == "directory":
        inventory["directory"] = "/another/parent"
    elif fault == "unsafe":
        inventory["files"]["../foreign"] = {"sha256": "2" * 64, "bytes": 1}
    elif fault == "missing_config":
        inventory["files"].pop("config.json")
    inventory["content_sha256"] = hashlib.sha256(
        json.dumps(inventory["files"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if fault == "digest":
        inventory["content_sha256"] = "0" * 64
    files["parent.json"] = json.dumps(inventory).encode()
    report["files"]["parent.json"] = hashlib.sha256(files["parent.json"]).hexdigest()
    with pytest.raises(ValueError, match="parent|Parent|inventory"):
        decode_plan(report, files, output, require_parent=True)


@pytest.mark.parametrize(
    "fault",
    [
        "schema",
        "scope",
        "execution",
        "unknown",
        "plan",
        "boolean_task",
        "missing",
        "extra",
        "bytes",
        "rehashed",
        "relocate",
        "producer",
    ],
)
def test_pure_decoder_rederives_plan_and_refuses_changed_controls(documents, tmp_path, fault):
    output, report, files = prepare_documents(documents, tmp_path)
    if fault == "schema":
        report["schema_version"] = 1
    elif fault == "scope":
        report["scope"] = "executed"
    elif fault == "execution":
        report["execution_supported"] = True
    elif fault == "unknown":
        report["extra"] = "ignored?"
    elif fault == "plan":
        report["plan"]["trainer_world_size"] = 1
    elif fault == "boolean_task":
        report["plan"]["tasks"][0]["task"] = False
    elif fault == "missing":
        files.pop("inference.toml")
    elif fault == "extra":
        files["foreign.toml"] = b""
    elif fault in {"bytes", "rehashed"}:
        files["inference.toml"] += b"\n# changed\n"
        if fault == "rehashed":
            report["files"]["inference.toml"] = hashlib.sha256(files["inference.toml"]).hexdigest()
    elif fault == "relocate":
        output = output / "elsewhere"
    else:
        report["producer"]["packages"] = {}
    with pytest.raises(ValueError):
        decode_plan(report, files, output)


@pytest.mark.parametrize("option", ["inference", "deployment", "pin_parent"])
def test_new_options_require_the_complete_component_set(documents, tmp_path, option):
    paths = write_inputs(documents, tmp_path)
    selected = {key: paths[key] for key in ("trainer", "orchestrator", "bindings")}
    selected[option] = True if option == "pin_parent" else paths[option]
    with pytest.raises(ValueError, match="requires|together"):
        prepare(**selected, output=tmp_path / "prepared")


def test_cli_schema2_and_complete_string_bindings(documents, tmp_path, monkeypatch, capsys):
    for role in ("trainer", "orchestrator", "inference"):
        documents[role]["model"]["name"] = "${PARENT}"
    paths = write_inputs(documents, tmp_path)
    paths["bindings"].write_text(json.dumps({"PARENT": "/models/a 'quote' $(literal)"}))
    argv = ["prepare_components"]
    for key, path in paths.items():
        argv.extend(["--" + key, str(path)])
    argv.extend(["--output", str(tmp_path / "prepared")])
    monkeypatch.setattr(sys, "argv", argv)
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == 2 and report["bound_names"] == ["PARENT"]
    effective = tomllib.loads((tmp_path / "prepared/trainer.effective.toml").read_text())
    assert effective["model"]["name"] == "/models/a 'quote' $(literal)"
