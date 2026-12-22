"""Pure preparation contracts; no distributed execution or numerical qualification."""

import copy
import hashlib
import json
import sys
import tomllib
from pathlib import Path

import pytest
import tomli_w

from prime_rl.utils.component_plan import decode_plan, producer_context, resolve_plan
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
            "model": {"name": "/models/policy", "max_model_len": 64},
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


@pytest.fixture
def native_documents(documents):
    options = dict(
        provider_sha256="a" * 64,
        interface_sha256="b" * 64,
        trainer_runtime_sha256="c" * 64,
        sampler_runtime_sha256="d" * 64,
        blas_preference="cublas",
        sampler_linear="torch",
    )
    return native_config_documents(documents, options)


def native_config_documents(documents, options):
    for name in ("trainer", "inference"):
        documents[name]["native_bf16"] = dict(options)
    documents["trainer"]["model"]["compile"] = "None"
    documents["inference"]["model"].update(dtype="bfloat16", enforce_eager=True)
    documents["inference"].update(
        preserve_hf_qwen3_ops=True,
        enable_fp32_lm_head=True,
        enable_prefix_caching=False,
        vllm_extra=dict(model_impl="transformers", attention_backend="TRITON_ATTN", enable_chunked_prefill=False),
    )
    return documents


def test_separated_native_bf16_preserves_recipe_and_completion_options(native_documents, tmp_path):
    native_documents["deployment"].update(num_train_nodes=1, gpus_per_node=4)
    native_documents["orchestrator"].update(num_train_workers=4, max_steps=7, seq_len=2048)
    native_documents["trainer"].update(max_steps=7)
    native_documents["trainer"]["model"]["seq_len"] = 2048
    native_documents["inference"]["model"]["max_model_len"] = 2048
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "config.json").write_text("{}")
    (parent / "model.safetensors").write_bytes(b"CPU fixture")
    for name in ("trainer", "orchestrator", "inference"):
        native_documents[name]["model"]["name"] = str(parent)
    output, handoff, files = prepare_documents(native_documents, tmp_path, pin_parent=True)
    assert decode_plan(handoff, files, output, expected_producer=producer_context()) == handoff["plan"]
    report = prepare_run(output)
    assert report["status"] == "incomplete" and report["failure"] is None
    assert report["configured"]["native_bf16"] == native_documents["trainer"]["native_bf16"]
    assert report["configured"]["trainer_ranks"] == [0, 1, 2, 3]
    assert report["configured"]["max_steps"] == 7
    assert report["plan"]["nodes"] == 2
    trainer = tomllib.loads(files["trainer.effective.toml"].decode())
    orch = tomllib.loads(files["orchestrator.effective.toml"].decode())
    assert trainer["model"]["optimization_dtype"] == trainer["model"]["reduce_dtype"] == "float32"
    assert orch["seq_len"] == 2048 and orch["batch_size"] == 32 and orch["group_size"] == 8
    assert not (output / "run").exists() and not report["qualified"]


@pytest.mark.parametrize(
    "fault",
    [None, "host", "world_size", "quantized", "profile", "port", "timeout", "orch_world_size", "two_updates"],
)
def test_prepared_nccl_requires_explicit_matched_transport_and_native_profile(native_documents, fault):
    transfer = {
        "type": "nccl",
        "host": "trainer-zero",
        "port": 29501,
        "inference_world_size": 1,
        "timeout": 1200,
        "quantize_in_weight_transfer": False,
    }
    for name in ("trainer", "orchestrator"):
        native_documents[name]["weight_broadcast"] = dict(transfer)
    native_documents["inference"]["weight_broadcast"] = {"type": "nccl"}
    if fault == "host":
        native_documents["orchestrator"]["weight_broadcast"]["host"] = "other"
    elif fault == "world_size":
        for name in ("trainer", "orchestrator"):
            native_documents[name]["weight_broadcast"]["inference_world_size"] = 2
    elif fault == "quantized":
        native_documents["trainer"]["weight_broadcast"]["quantize_in_weight_transfer"] = True
    elif fault == "profile":
        native_documents["trainer"].pop("native_bf16")
    elif fault == "port":
        native_documents["orchestrator"]["weight_broadcast"]["port"] = 29502
    elif fault == "timeout":
        native_documents["orchestrator"]["weight_broadcast"]["timeout"] = 1201
    elif fault == "orch_world_size":
        native_documents["orchestrator"]["weight_broadcast"]["inference_world_size"] = 2
    elif fault == "two_updates":
        for name in ("trainer", "orchestrator"):
            native_documents[name]["max_steps"] = 2
    if fault:
        messages = {
            "host": "same explicit trainer-zero rendezvous host",
            "world_size": "exact policy receiver count",
            "quantized": "quantiz",
            "profile": "matched explicit native BF16 profile",
            "port": r"Component mismatch for weight_broadcast\.port",
            "timeout": r"Component mismatch for weight_broadcast\.timeout",
            "orch_world_size": r"Component mismatch for weight_broadcast\.inference_world_size",
            "two_updates": "at least three updates",
        }
        with pytest.raises(ValueError, match=messages[fault]):
            resolve_plan(native_documents, Path("/fresh/run"))
    else:
        _, effective, plan = resolve_plan(native_documents, Path("/fresh/run"))
        assert plan["nccl"] == transfer
        assert effective["trainer"]["model"]["optimization_dtype"] == "float32"
        assert effective["trainer"]["model"]["reduce_dtype"] == "float32"


@pytest.mark.parametrize(
    "example_name,trainer_ranks,judge_file,colocated",
    [
        ("nccl-policy-test", 1, None, False),
        ("nccl-services-test", 4, "judge.toml", False),
        ("nccl-services-test", 4, "judge-max16.toml", False),
        ("recovery/prelude-services", 4, "judge.toml", False),
        ("recovery/prelude-services", 4, "judge-tp2-max16.toml", False),
        ("nccl-services-test", 4, "judge-tp2-max16.toml", False),
        ("recovery/prelude-services", 4, "judge-tp2-max16.toml", True),
    ],
)
def test_actual_nccl_example_prepares_two_receivers(tmp_path, example_name, trainer_ranks, judge_file, colocated):
    recovery = example_name.startswith("recovery/")
    example = Path(__file__).parents[2] / ("configs" if recovery else "configs/prelude/run3-services") / example_name
    bindings = json.loads((example / "bindings.example.json").read_text())
    for key in bindings:
        if key.endswith("_SHA256"):
            bindings[key] = "a" * 64
    bindings.update(POLICY_MODEL="/models/policy", TRAINER_ZERO_HOST="trainer")
    if trainer_ranks == 4:
        bindings.update(
            JUDGE_MODEL="/models/judge",
            JUDGE_URL="http://judge:8100",
            ROLLOUT_URL_01="http://policy:8000/v1",
            ROLLOUT_URL_02="http://policy:8001/v1",
        )
    if colocated:
        bindings.update(
            JUDGE_URL="http://127.0.0.1:8100",
            ROLLOUT_URL_01="http://127.0.0.1:8000/v1",
            ROLLOUT_URL_02="http://127.0.0.1:8001/v1",
        )
    recovery_args = {}
    if recovery:
        if "EXCLUDE_TASKS_PATH" in bindings:
            exclusions = tmp_path / "exclude-tasks.json"
            exclusions.write_text("{}\n")
            bindings["EXCLUDE_TASKS_PATH"] = str(exclusions)
        for key in ("POLICY_MODEL", "JUDGE_MODEL"):
            parent = tmp_path / key.lower()
            parent.mkdir()
            (parent / "config.json").write_text("{}")
            (parent / "model.safetensors").write_bytes(b"Explicit CPU preparation fixture")
            bindings[key] = str(parent)
        source = tmp_path / "environment.py"
        source.write_text("# Explicit CPU source inventory fixture\n")
        declaration = json.loads((example / "recovery-inputs.example.json").read_text())
        for entry in declaration["environments"].values():
            entry.update(source_roots=[str(source)], data_roots=[], data_identity="caller_attested")
        recovery_path = tmp_path / "recovery-inputs.json"
        recovery_path.write_text(json.dumps(declaration))
        recovery_args = {"recovery": recovery_path, "pin_parent": True}
    paths = tmp_path / "paths.json"
    paths.write_text(json.dumps(bindings))
    output = tmp_path / "prepared"
    report = prepare(
        **{name: example / (name + ".toml") for name in ("trainer", "orchestrator", "inference")},
        deployment=example / ("deployment-single-node.toml" if colocated else "deployment.toml"),
        bindings=paths,
        output=output,
        **({"judge": example / judge_file} if judge_file else {}),
        **recovery_args,
    )
    plan = report["plan"]
    assert plan["nccl"]["inference_world_size"] == 2
    assert plan["max_steps"] == (8 if recovery else 5) and ("judge" in plan) == (trainer_ranks == 4)
    assert plan["trainer_world_size"] == trainer_ranks
    assert plan["gpus_per_node"] == (8 if colocated else trainer_ranks)
    assert plan["nodes"] == (1 if colocated else 3)
    assert len(plan["policies"]) == 2
    files = {name: (output / name).read_bytes() for name in report["files"]}
    assert decode_plan(report, files, output, expected_producer=producer_context()) == plan
    if trainer_ranks == 4:
        assert plan["tasks"][0]["trainer_ranks"] == [0, 1, 2, 3]
        assert [policy["task"] for policy in plan["policies"]] == ([0, 0] if colocated else [1, 1])
        assert [policy["gpu"] for policy in plan["policies"]] == ([4, 5] if colocated else [0, 1])
        assert [policy["port"] for policy in plan["policies"]] == [8000, 8001]
        judge_tp = 2 if judge_file == "judge-tp2-max16.toml" else 1
        assert plan["judge"]["task"] == (0 if colocated else 2) and plan["judge"]["gpus"] == judge_tp
        effective = tomllib.loads(files["trainer.effective.toml"].decode())
        assert effective["model"]["optimization_dtype"] == effective["model"]["reduce_dtype"] == "float32"
        assert effective["model"]["optim_cpu_offload"] is False
        assert effective["model"]["compute_dtype"] == "bfloat16"
        assert effective["model"]["ac"]["freq"] == 1
        assert effective["optim"]["type"] == "adamw"
        if recovery:
            assert plan["recovery"]["resume_step"] is None
            assert effective["ckpt"]["interval"] == 3
            assert effective["ckpt"]["keep_last"] == effective["ckpt"]["keep_interval"] == "None"
        judge = tomllib.loads(files["judge.effective.toml"].decode())
        original = tomllib.loads((example / "judge.toml").read_text())
        selected = tomllib.loads((example / judge_file).read_text())
        if judge_file in {"judge-max16.toml", "judge-tp2-max16.toml"}:
            assert selected.pop("max_num_seqs") == judge["max_num_seqs"] == 16
        else:
            assert "max_num_seqs" not in judge
        if judge_tp == 2:
            assert selected["parallel"]["tp"] == 2
            selected["parallel"]["tp"] = 1
        assert selected == original
        from prime_rl.configs.inference import InferenceConfig

        config = InferenceConfig.model_validate(judge)
        assert getattr(config.to_vllm(), "max_num_seqs", None) == (16 if judge_file != "judge.toml" else None)
        assert judge["model"]["dtype"] == "bfloat16" and judge["model"]["max_model_len"] == 4096
        assert judge["parallel"] == {"tp": judge_tp, "dp": 1}
        assert judge["enable_fp32_lm_head"] is judge["enable_fp32_router_logits"] is True
    assert json.loads((example / "PROVENANCE.json").read_text())["simulation"] is None


@pytest.mark.parametrize("fault", ["trainer_only", "sampler_only", "different", "one_step", "skinny", "marker"])
def test_separated_native_bf16_refuses_incomplete_or_conflicting_contract(native_documents, tmp_path, fault):
    if fault in {"trainer_only", "sampler_only"}:
        del native_documents["inference" if fault == "trainer_only" else "trainer"]["native_bf16"]
    elif fault == "different":
        native_documents["inference"]["native_bf16"]["provider_sha256"] = "e" * 64
    elif fault == "one_step":
        for name in ("trainer", "orchestrator"):
            native_documents[name]["max_steps"] = 1
    else:
        key = "VLLM_ROCM_USE_SKINNY_GEMM" if fault == "skinny" else "PRIME_RL_NATIVE_BF16_SKINNY_BEFORE"
        native_documents["inference"]["env_vars"] = {key: "1"}
    with pytest.raises(ValueError, match="native_bf16|Native BF16|prepared workers own"):
        prepare_documents(native_documents, tmp_path)
    assert not (tmp_path / "prepared").exists()


def test_separated_native_bf16_rejects_inherited_process_marker(native_documents, tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "config.json").write_text("{}")
    (parent / "model.safetensors").write_bytes(b"CPU fixture")
    for name in ("trainer", "orchestrator", "inference"):
        native_documents[name]["model"]["name"] = str(parent)
    output, _, _ = prepare_documents(native_documents, tmp_path, pin_parent=True)
    monkeypatch.setenv("PRIME_RL_NATIVE_BF16_SKINNY_BEFORE", "<unset>")
    with pytest.raises(ValueError, match="process/observation controls"):
        prepare_run(output)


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
    assert report["schema_version"] == 2 and report["execution_supported"] is True
    assert report["scope"] == "configuration_only" and report["pending"]
    assert report["producer"]["packages"]["tomli-w"]
    assert report["producer"]["python"]["version"] == list(sys.version_info[:3])
    assert {
        "utils/config.py",
        "utils/prepare_rl.py",
        "utils/validation.py",
        "configs/inference.py",
        "configs/trainer.py",
        "configs/orchestrator.py",
        "configs/rl.py",
    } <= report["producer"]["source_modules"].keys()
    assert decode_plan(report, files, output, expected_producer=producer_context()) == report["plan"]
    assert not (output / "run").exists()
    with pytest.raises(ValueError, match="--pin-parent"):
        decode_plan(report, files, output, expected_producer=producer_context(), require_parent=True)
    with pytest.raises(ValueError, match="--pin-parent"):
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
    assert (
        decode_plan(report, files, output, expected_producer=producer_context(), require_parent=True) == report["plan"]
    )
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
    messages = {
        "model.cp": "Context parallelism requires",
        "model.ep": "EP is only supported",
        "model.dp_replicate": "one FSDP shard group",
        "max_concurrent_runs": "Optimizer CPU offload is not supported",
        "enable_token_export": "with token export",
        "ckpt.resume_step": "checkpoint resume step",
        "ckpt.weights_only": "fresh full checkpoint",
        "ckpt.weights.save_format": "fresh full checkpoint",
        "ckpt.skip_gather_master_weights": "fresh full checkpoint",
        "ckpt.output_dir": "external checkpoint output",
        "max_steps": "Component mismatch for max_steps",
        "num_train_workers": "must equal the trainer world size",
        "model.client.weight_update_consistency": "must use request_drain",
        "model.client.base_url": "direct loopback HTTP",
        "model.client.request_drain_timeout_s": "timeouts must agree",
        "parallel.tp": "one TP1/DP1 policy API",
        "parallel.dp": "request_drain requires one API/replica",
        "api_server_count": "request_drain requires one API/replica",
        "dry_run": "locally without Slurm submission or dry-run",
        "weight_update_consistency": "must use request_drain",
        "weight_broadcast.type": "request_drain requires one API/replica",
        "model.name": "same absolute local parent",
        "model.chat_template": "Inference chat_template.*does not match",
        "vllm_extra.tokenizer": "tokenizer in the pinned parent",
        "vllm_extra.tensor_parallel_size": "vllm_extra.tensor_parallel_size must match",
        "vllm_extra.model": "vllm_extra.model must match",
        "vllm_extra.load_format": "requires real parent weights",
        "output_dir": "fresh preparation directory",
    }
    target = documents[role]
    parts = path.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = value
    with pytest.raises(ValueError, match=messages[path]):
        prepare_documents(documents, tmp_path)
    assert not (tmp_path / "prepared").exists()


@pytest.mark.parametrize("role", ["trainer", "orchestrator", "inference"])
@pytest.mark.parametrize(
    "key",
    [
        "PYTHONPATH",
        "PYTHON_EXEC",
        "SLURM_PROCID",
        "ROCR_VISIBLE_DEVICES",
        "PRIME_RL_OBSERVATION_ID",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "LOCAL_WORLD_SIZE",
        "NODE_RANK",
        "GROUP_RANK",
        "TORCHELASTIC_RUN_ID",
    ],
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


@pytest.mark.parametrize(
    "key,value,message",
    [
        (
            "base_url",
            ["http://127.0.0.1:8000/v1", "http://remote.invalid:8000/v1"],
            "distinct direct static",
        ),
        ("base_url", [], "distinct direct static"),
        ("admin_base_url", ["http://remote.invalid:8000/v1"], "same direct endpoint"),
        ("router_url", "http://remote.invalid", "distinct direct static"),
        ("elastic", {"hostname": "remote.invalid"}, "distinct direct static"),
    ],
)
def test_native_request_drain_rejects_unmanaged_client_routes(documents, key, value, message):
    documents["orchestrator"]["model"]["client"][key] = value
    with pytest.raises(ValueError, match=message):
        resolve_plan(documents, Path("/fresh/run"))


def test_same_direct_admin_endpoint_remains_supported(documents):
    documents["orchestrator"]["model"]["client"]["admin_base_url"] = ["http://127.0.0.1:8000/v1"]
    _, effective, _ = resolve_plan(documents, Path("/fresh/run"))
    assert effective["orchestrator"]["model"]["client"]["admin_base_url"] == ["http://127.0.0.1:8000/v1"]


def test_deployment_subset_is_closed_before_native_defaults_can_expand_it(documents):
    documents["deployment"]["roles"] = []
    with pytest.raises(ValueError, match="outside the separated-component subset"):
        resolve_plan(documents, Path("/fresh/run"))
    documents["deployment"].pop("roles")
    documents["deployment"]["nodes_per_fsdp_group"] = "None"
    assert resolve_plan(documents, Path("/fresh/run"))[2]["trainer_world_size"] == 16


@pytest.mark.parametrize(
    "key,value",
    [
        ("tensor_parallel_size", True),
        ("tensor_parallel_size", 2),
        ("max_model_len", 64.0),
        ("model", "/foreign"),
        ("additional_config", {"fp32_lm_head": 1, "fp32_router_logits": True}),
    ],
)
def test_vllm_native_duplicate_guard_checks_exact_types_and_values(documents, key, value):
    documents["inference"]["vllm_extra"] = {key: value}
    with pytest.raises(ValueError, match=f"vllm_extra.{key} must match"):
        resolve_plan(documents, Path("/fresh/run"))


def test_identical_native_vllm_values_remain_supported(documents):
    documents["inference"]["vllm_extra"] = {"tensor_parallel_size": 1, "max_model_len": 64}
    assert resolve_plan(documents, Path("/fresh/run"))[2]["nodes"] == 3


@pytest.mark.parametrize("value", [32, "None", None])
def test_inference_context_covers_the_authored_orchestrator_horizon(documents, value):
    if value is None:
        documents["inference"]["model"].pop("max_model_len")
    else:
        documents["inference"]["model"]["max_model_len"] = value
    with pytest.raises(ValueError, match="max_model_len.*orchestrator.seq_len"):
        resolve_plan(documents, Path("/fresh/run"))


def test_matching_latest_resume_settings_are_still_not_a_fresh_plan(documents):
    for role in ("trainer", "orchestrator"):
        documents[role]["ckpt"]["resume_step"] = -1
    with pytest.raises(ValueError, match="implicit latest/resume is unsupported"):
        resolve_plan(documents, Path("/fresh/run"))


@pytest.mark.parametrize(
    "url,message",
    [
        ("http://127.0.0.1:8000/v1\n", "whitespace or control"),
        ("http://127.0.0.1:8000/v\t1", "whitespace or control"),
        (" http://127.0.0.1:8000/v1", "whitespace or control"),
        ("http://127.0.0.1:8000/v1///", "direct loopback"),
    ],
)
def test_policy_url_is_checked_before_parser_normalization(documents, url, message):
    documents["orchestrator"]["model"]["client"]["base_url"] = [url]
    with pytest.raises(ValueError, match=message):
        resolve_plan(documents, Path("/fresh/run"))


@pytest.mark.parametrize("part", ["packages", "python", "source_modules"])
def test_decoder_reports_producer_drift_before_resolving_configs(documents, tmp_path, part):
    output, report, files = prepare_documents(documents, tmp_path)
    expected = producer_context()
    if part == "packages":
        expected[part]["tomli-w"] = "0.0.0"
    elif part == "python":
        expected[part]["version"][2] += 1
    else:
        expected[part]["configs/trainer.py"] = "0" * 64
    with pytest.raises(ValueError, match=f"producer context differs:.*{part}"):
        decode_plan(report, files, output, expected_producer=expected)


def test_decoder_uses_supplied_context_without_observing_source_or_environment(documents, tmp_path, monkeypatch):
    import prime_rl.utils.component_plan as module

    output, report, files = prepare_documents(documents, tmp_path)
    expected = producer_context()

    def forbidden(*args, **kwargs):
        raise AssertionError("Pure decoder must not observe filesystem or producer environment")

    monkeypatch.setattr(module, "version", forbidden)
    monkeypatch.setattr(module, "producer_context", forbidden)
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    assert decode_plan(report, files, output, expected_producer=expected) == report["plan"]


def test_relative_output_with_parent_traversal_is_normalized(documents, tmp_path, monkeypatch):
    paths = write_inputs(documents, tmp_path)
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    report = prepare(**paths, output=Path("../prepared"))
    assert report["run_dir"] == str(tmp_path / "prepared/run")


@pytest.mark.parametrize(
    "fault,message",
    [
        ("missing", "No such file"),
        ("no_safetensors", "local safetensors"),
        ("no_config", "config.json"),
        ("symlink", "canonical parent path"),
    ],
)
def test_cli_parent_pin_failures_are_actionable_without_tracebacks(
    documents, tmp_path, monkeypatch, capsys, fault, message
):
    parent = tmp_path / "parent"
    if fault != "missing":
        parent.mkdir()
        if fault != "no_safetensors":
            (parent / "model.safetensors").write_bytes(b"fixture")
        if fault != "no_config":
            (parent / "config.json").write_text("{}")
    if fault == "symlink":
        alias = tmp_path / "alias"
        alias.symlink_to(parent, target_is_directory=True)
        parent = alias
    for role in ("trainer", "orchestrator", "inference"):
        documents[role]["model"]["name"] = str(parent)
    paths = write_inputs(documents, tmp_path)
    argv = ["prepare_components", "--pin-parent", "--output", str(tmp_path / "prepared")]
    for key, path in paths.items():
        argv.extend(["--" + key, str(path)])
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert message in stderr and "Traceback" not in stderr
    assert not (tmp_path / "prepared").exists()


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
        decode_plan(report, files, output, expected_producer=producer_context(), require_parent=True)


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
        "bound_names",
        "kind",
        "status",
        "pending",
        "rehashed_bindings",
        "rehashed_template",
    ],
)
def test_pure_decoder_rederives_plan_and_refuses_changed_controls(documents, tmp_path, fault):
    output, report, files = prepare_documents(documents, tmp_path)
    if fault == "schema":
        report["schema_version"] = 1
    elif fault == "scope":
        report["scope"] = "executed"
    elif fault == "execution":
        report["execution_supported"] = False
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
    elif fault in {"bound_names", "pending"}:
        report[fault] = ["changed"]
    elif fault in {"kind", "status"}:
        report[fault] = "changed"
    elif fault == "rehashed_bindings":
        files["bindings.json"] = b'{"UNUSED":"value"}'
        report["files"]["bindings.json"] = hashlib.sha256(files["bindings.json"]).hexdigest()
    elif fault == "rehashed_template":
        template = tomllib.loads(files["inference.template.toml"].decode())
        template["model"]["max_model_len"] = 128
        files["inference.template.toml"] = tomli_w.dumps(template).encode()
        report["files"]["inference.template.toml"] = hashlib.sha256(files["inference.template.toml"]).hexdigest()
    else:
        report["producer"]["packages"] = {}
    with pytest.raises(ValueError):
        decode_plan(report, files, output, expected_producer=producer_context())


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


def single_node_documents(documents, *, replicas=2, judge=False):
    documents = copy.deepcopy(documents)
    documents["deployment"] = dict(type="single_node", gpus_per_node=8, num_train_gpus=4, num_infer_gpus=replicas)
    documents["orchestrator"]["num_train_workers"] = 4
    documents["orchestrator"]["model"]["client"].update(
        base_url=[f"http://127.0.0.1:{8000 + index}/v1" for index in range(replicas)],
        request_drain_replicas=replicas,
    )
    documents["inference"]["server"] = {"port": 8000, "host": "127.0.0.1"}
    documents["inference"]["data_parallel_rpc_port"] = 13361
    if documents["trainer"].get("native_bf16") is not None:
        for name in ("trainer", "orchestrator"):
            documents[name]["weight_broadcast"] = {
                "type": "nccl",
                "host": "cpu-trainer",
                "port": 29501,
                "inference_world_size": replicas,
                "quantize_in_weight_transfer": False,
            }
        documents["inference"]["weight_broadcast"] = {"type": "nccl"}
    for name in ("trainer", "orchestrator"):
        if documents[name]["weight_broadcast"]["type"] == "nccl":
            documents[name]["weight_broadcast"]["inference_world_size"] = replicas
    if judge:
        documents["deployment"]["num_rm_gpus"] = 2
        documents["judge"] = {
            "model": {"name": "/models/judge", "max_model_len": 128, "dtype": "bfloat16"},
            "parallel": {"tp": 2, "dp": 1},
            "server": {"host": "127.0.0.1", "port": 8100},
            "data_parallel_rpc_port": 13371,
        }
        documents["orchestrator"]["train"]["env"].append(
            {
                "id": "rubric-judge-env",
                "name": "judge-think",
                "args": {
                    "custom_rm": True,
                    "judge_model_path": "/models/judge",
                    "rm_server_url": "http://127.0.0.1:8100",
                },
            }
        )
    return documents


@pytest.mark.parametrize("replicas,judge", [(1, False), (2, False), (1, True), (2, True)])
def test_single_node_components_prepare_explicit_slots_and_preserve_science(
    native_documents, tmp_path, replicas, judge
):
    from prime_rl.utils.component_services import selected_devices
    from prime_rl.utils.device_visibility import child_gpu_environment
    from prime_rl.utils.run_prepared_components import commands

    docs = single_node_documents(native_documents, replicas=replicas, judge=judge)
    if replicas == 1:
        docs["inference"].pop("data_parallel_rpc_port")
    output, handoff, files = prepare_documents(docs, tmp_path)
    plan = decode_plan(handoff, files, output, expected_producer=producer_context())
    assert plan["layout"] == "single_node" and plan["nodes"] == 1 and plan["coordinator_task"] == 0
    assert plan["trainer_world_size"] == 4 and plan["gpus_per_node"] == 8
    assert plan["tasks"][0]["role"] == "colocated" and plan["tasks"][0]["trainer_ranks"] == list(range(4))
    actual = selected_devices(plan, 0, list(range(10, 18)))
    expected = {"trainer": [10, 11, 12, 13], "orchestrator": []}
    expected.update({f"inference-{index}": [14 + index] for index in range(replicas)})
    if judge:
        expected["judge"] = [14 + replicas, 15 + replicas]
    assert actual == expected
    assert child_gpu_environment(actual["trainer"], rocm=True) == {
        "ROCR_VISIBLE_DEVICES": "10,11,12,13",
        "HIP_VISIBLE_DEVICES": "0,1,2,3",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "GPU_DEVICE_ORDINAL": "0,1,2,3",
    }
    argv = commands(output, plan, 0, "/python", "host:29531", "attempt")
    assert set(argv) == set(expected)
    assert {"--nnodes=1", "--nproc-per-node=4", "--node-rank=0"} <= set(argv["trainer"])
    for index in range(replicas):
        config = tomllib.loads(files[f"inference-{index}.effective.toml"].decode())
        assert config["server"]["port"] == 8000 + index
        assert config["data_parallel_rpc_port"] == (13345 if replicas == 1 else 13361) + index
        assert config["parallel"] == {"tp": 1, "dp": 1}
    train = tomllib.loads(files["trainer.effective.toml"].decode())
    assert train["model"]["optimization_dtype"] == train["model"]["reduce_dtype"] == "float32"
    for kind, change in [("layout", "other"), ("coordinator_task", 1), ("trainer_world_size", 8)]:
        broken = copy.deepcopy(handoff)
        broken["plan"][kind] = change
        with pytest.raises(ValueError, match="plan differs"):
            decode_plan(broken, files, output, expected_producer=producer_context())
    broken = copy.deepcopy(plan)
    broken["tasks"][0]["component_devices"]["inference-0"] = [0]
    with pytest.raises(ValueError, match="disjoint"):
        selected_devices(broken, 0, list(range(8)))


@pytest.mark.parametrize(
    "fault",
    [
        "bool",
        "zero",
        "negative",
        "missing",
        "overbooked",
        "extra_rm",
        "missing_rm",
        "wrong_rm",
        "url_count",
        "drain_count",
        "receiver_count",
        "http_port",
        "rpc_port",
        "rpc_overflow",
        "nccl_port",
        "remote_judge",
        "remote_policy",
        "remote_policy_listener",
        "mixed",
    ],
)
def test_single_node_rejects_invalid_resources_and_service_placement(native_documents, fault):
    docs = single_node_documents(native_documents, judge=fault != "extra_rm")
    if fault in {"bool", "zero", "negative"}:
        docs["deployment"]["num_train_gpus"] = {"bool": True, "zero": 0, "negative": -1}[fault]
    elif fault == "missing":
        del docs["deployment"]["num_train_gpus"]
    elif fault == "overbooked":
        docs["deployment"]["gpus_per_node"] = 7
    elif fault == "extra_rm":
        docs["deployment"]["num_rm_gpus"] = "None"
    elif fault == "missing_rm":
        del docs["deployment"]["num_rm_gpus"]
    elif fault == "wrong_rm":
        docs["deployment"]["num_rm_gpus"] = 1
    elif fault == "url_count":
        docs["orchestrator"]["model"]["client"]["base_url"].pop()
    elif fault == "drain_count":
        docs["orchestrator"]["model"]["client"]["request_drain_replicas"] = 1
    elif fault == "receiver_count":
        docs["trainer"]["weight_broadcast"]["inference_world_size"] = 1
    elif fault in {"http_port", "rpc_port", "nccl_port"}:
        port = {"http_port": 8000, "rpc_port": 13361, "nccl_port": docs["trainer"]["weight_broadcast"]["port"]}[fault]
        docs["judge"]["server"]["port"] = port
        docs["orchestrator"]["train"]["env"][-1]["args"]["rm_server_url"] = f"http://127.0.0.1:{port}"
    elif fault == "rpc_overflow":
        docs["inference"]["data_parallel_rpc_port"] = 65535
    elif fault == "remote_judge":
        docs["orchestrator"]["train"]["env"][-1]["args"]["rm_server_url"] = "http://remote:8100"
    elif fault == "remote_policy":
        docs["orchestrator"]["model"]["client"]["base_url"][0] = "http://remote:8000/v1"
    elif fault == "remote_policy_listener":
        docs["inference"]["server"]["host"] = "192.0.2.10"
    else:
        docs["deployment"]["num_train_nodes"] = 1
    expected = {
        "overbooked": "Total GPU count.*exceeds gpus_per_node",
        "remote_policy_listener": "Inference must listen on loopback or a local wildcard",
    }.get(fault)
    with pytest.raises(ValueError, match=expected):
        resolve_plan(docs, Path("/fresh/run"))


def test_managed_judge_and_replicas_pin_exact_layout_and_models(documents, tmp_path):
    from prime_rl.utils.component_services import selected_devices

    documents["deployment"].update(num_train_nodes=1, gpus_per_node=2, num_infer_replicas=3, policy_replicas_per_node=2)
    documents["orchestrator"]["num_train_workers"] = 2
    urls = ["http://policy-a:8000/v1", "http://policy-a:8001/v1", "http://policy-b:8000/v1"]
    documents["orchestrator"]["model"]["client"].update(base_url=urls, request_drain_replicas=3)
    for label in ("parent", "judge-model"):
        model = tmp_path / label
        model.mkdir()
        (model / "config.json").write_text("{}")
        (model / "model.safetensors").write_bytes(label.encode())
    for name in ("trainer", "orchestrator", "inference"):
        documents[name]["model"]["name"] = str(tmp_path / "parent")
    documents["judge"] = {
        "api_server_count": 1,
        "model": {"name": str(tmp_path / "judge-model"), "max_model_len": 128, "dtype": "bfloat16"},
        "parallel": {"tp": 1, "dp": 2},
        "server": {"port": 8100},
    }
    documents["orchestrator"]["train"]["env"].append(
        {
            "id": "rubric-judge-env",
            "name": "judge-think",
            "args": {
                "custom_rm": True,
                "judge_model_path": str(tmp_path / "judge-model"),
                "rm_server_url": "http://judge-host:8100",
            },
        }
    )
    output, handoff, files = prepare_documents(documents, tmp_path, pin_parent=True)
    plan = decode_plan(handoff, files, output, expected_producer=producer_context(), require_parent=True)
    assert plan["nodes"] == 4 and plan["judge"]["task"] == 3
    assert [p["task"] for p in plan["policies"]] == [1, 1, 2]
    assert selected_devices(plan, 1, [4, 7]) == {"inference-0": [4], "inference-1": [7], "orchestrator": []}
    assert selected_devices(plan, 3, [4, 7]) == {"judge": [4, 7]}
    report = prepare_run(output)
    assert report["judge_parent"]["directory"] == str(tmp_path / "judge-model")
    assert report["configured"]["policy_replicas"] == 3 and not report["qualified"]
    (tmp_path / "judge-model/model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Judge model changed"):
        prepare_run(output)


@pytest.mark.parametrize(
    "fault", [None, "url", "model", "teacher", "judge_parallel", "judge_controls", "port", "gpu", "nccl", "resume"]
)
def test_services_refuse_mismatched_or_unsupported_contract(documents, tmp_path, fault):
    documents["deployment"].update(num_infer_replicas=2, policy_replicas_per_node=2)
    documents["orchestrator"]["model"]["client"]["request_drain_replicas"] = 2
    documents["orchestrator"]["model"]["client"]["base_url"] = ["http://policy:8000/v1", "http://policy:8001/v1"]
    documents["judge"] = {
        "api_server_count": 1,
        "model": {"name": "/models/judge", "max_model_len": 128, "dtype": "bfloat16"},
        "server": {"port": 8100},
    }
    args = {"custom_rm": True, "judge_model_path": "/models/judge", "rm_server_url": "http://judge:8100"}
    documents["orchestrator"]["train"]["env"].append({"id": "rubric-judge-env", "args": args})
    if fault is None:
        _, report, _ = prepare_documents(documents, tmp_path)
        assert len(report["plan"]["policies"]) == 2 and report["plan"]["judge"]
        return
    if fault == "url":
        args["rm_server_url"] = "http://judge:8101"
    elif fault == "model":
        args["judge_model_path"] = "/models/other"
    elif fault == "teacher":
        documents["orchestrator"]["train"]["env"].append({"id": "other", "args": dict(args)})
    elif fault == "judge_parallel":
        documents["judge"]["parallel"] = {"dp": 16}
    elif fault == "judge_controls":
        documents["judge"]["vllm_extra"] = {"load_format": "dummy"}
    elif fault == "port":
        documents["orchestrator"]["model"]["client"]["base_url"][1] = "http://policy:8000/v1"
    elif fault == "gpu":
        documents["deployment"]["policy_replicas_per_node"] = 9
    elif fault == "nccl":
        documents["trainer"]["weight_broadcast"]["type"] = "nccl"
    elif fault == "resume":
        documents["trainer"]["ckpt"]["resume_step"] = -1
    with pytest.raises(ValueError):
        prepare_documents(documents, tmp_path)
    assert not (tmp_path / "prepared").exists()


@pytest.mark.parametrize("content", [None, "", "[]", "{", '{"toy": 2}', "{}\n", '{"toy": [0, 2, "3"]}'])
def test_prepared_exclusions_use_native_loader_before_publication(documents, tmp_path, content):
    from prime_rl.orchestrator.train_source import load_exclude_tasks
    from prime_rl.utils.run_prepared_components import prepare_component_run

    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "config.json").write_text("{}")
    (parent / "model.safetensors").write_bytes(b"CPU parent inventory fixture")
    for role in ("trainer", "orchestrator", "inference"):
        documents[role]["model"]["name"] = str(parent)
    exclusions = tmp_path / "exclude-tasks.json"
    if content is not None:
        exclusions.write_text(content)
    documents["orchestrator"]["exclude_tasks_path"] = str(exclusions)
    if content not in ("{}\n", '{"toy": [0, 2, "3"]}'):
        with pytest.raises((OSError, ValueError)):
            load_exclude_tasks(exclusions)
        with pytest.raises(ValueError, match="JSON object.*use {} for no exclusions") as failure:
            prepare_documents(documents, tmp_path, pin_parent=True)
        assert str(exclusions) in str(failure.value)
        assert isinstance(failure.value.__cause__, (OSError, ValueError))
        assert not (tmp_path / "prepared").exists()
        # Configuration-only preparation remains independent of runtime file access.
        output, _, _ = prepare_documents(documents, tmp_path, pin_parent=False)
        assert output.exists()
        return
    expected = {} if content == "{}\n" else {"toy": {0, 2, 3}}
    assert load_exclude_tasks(exclusions) == expected
    output, _, _ = prepare_documents(documents, tmp_path, pin_parent=True)
    prepare_component_run(output)
    exclusions.write_text("")
    with pytest.raises(ValueError, match="JSON object.*use {} for no exclusions") as failure:
        prepare_component_run(output)
    assert str(exclusions) in str(failure.value)
    assert isinstance(failure.value.__cause__, json.JSONDecodeError)
    assert not (output / "component-execution").exists()
