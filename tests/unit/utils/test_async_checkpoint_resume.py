import json
import os
import shutil
from pathlib import Path

import pytest

from prime_rl.utils import async_checkpoint_resume as resume
from prime_rl.utils import checkpoint_observation as observation


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def startup_logs():
    trainer = "\n".join(["Broadcasting startup policy weights (v2) to inference engines"] * 4)
    trainer += "\nStep 3 | 1s | Loss 0.1\nStep 4 | 1s | Loss 0.1\nRL trainer finished!"
    orchestrator = "\n".join(
        [
            "Resuming orchestrator from checkpoint step 2",
            "Updating policy in-flight to v2",
            "All inference engines paused",
            "Created NCCL_READY marker at /fresh/trainer/run_default/broadcasts/step_2/NCCL_READY",
            "All inference engines resumed",
            "Starting orchestrator loop (max_steps=4)",
        ]
    )
    policies = {
        role: 'INFO: 127.0.0.1:1234 - "POST /update_weights HTTP/1.1" 200 OK' for role in ("policy-0", "policy-1")
    }
    return trainer, orchestrator, policies, Path("/fresh/trainer/run_default")


@pytest.mark.parametrize("steps", [[3], [4], [1, 2, 3, 4], [2, 3, 4], [3, 4, 5]])
def test_only_two_resumed_updates_are_accepted(steps):
    log = "\n".join(f"Step {step} | 1s | Loss 0.1" for step in steps) + "\nRL trainer finished!"
    with pytest.raises(ValueError, match="exactly updates 3 and 4"):
        resume.completed_updates_and_reloads(log, "Updated weights to step 2 in 1s")


@pytest.mark.parametrize("versions", [[], [0], [1, 2], [2, 2], [2, 3]])
def test_only_one_startup_v2_reload_is_accepted(versions):
    trainer, log, policies, output = startup_logs()
    log = log.replace(
        "Updating policy in-flight to v2", "\n".join(f"Updating policy in-flight to v{version}" for version in versions)
    )
    with pytest.raises(ValueError, match="exactly the startup"):
        resume.completed_updates_and_reloads(trainer, log, policies, output)


def test_resumed_completion_accepts_actual_ansi_native_log_form():
    trainer, orchestrator, policies, output = startup_logs()
    trainer = trainer.replace("Step 3", "\x1b[22mStep 3")
    steps, reloads = resume.completed_updates_and_reloads(trainer, orchestrator, policies, output)
    assert steps == [3, 4]
    assert [row["version"] for row in reloads] == [2]


@pytest.mark.parametrize(
    "damage",
    ["missing_rank", "failed_http", "missing_http", "duplicate_http", "watcher_reload", "wrong_marker", "wrong_order"],
)
def test_startup_transfer_needs_all_native_protocol_evidence(damage):
    trainer, orchestrator, policies, output = startup_logs()
    if damage == "missing_rank":
        trainer = trainer.replace("Broadcasting startup policy weights (v2) to inference engines\n", "", 1)
    elif damage == "failed_http":
        policies["policy-0"] = policies["policy-0"].replace("200", "500")
    elif damage == "missing_http":
        policies["policy-0"] = ""
    elif damage == "duplicate_http":
        policies["policy-0"] += "\n" + policies["policy-0"]
    elif damage == "watcher_reload":
        orchestrator += "\nUpdated weights to step 3 in 1s"
    elif damage == "wrong_marker":
        orchestrator = orchestrator.replace("broadcasts/step_2", "broadcasts/step_1")
    else:
        orchestrator = orchestrator.replace(
            "All inference engines resumed\nStarting orchestrator loop (max_steps=4)",
            "Starting orchestrator loop (max_steps=4)\nAll inference engines resumed",
        )
    with pytest.raises(ValueError):
        resume.completed_updates_and_reloads(trainer, orchestrator, policies, output)


@pytest.fixture
def loaded(tmp_path):
    prepared = tmp_path / "prepared"
    receipts = prepared / "load-receipts"
    receipts.mkdir(parents=True)
    chunks = [{"offsets": [rank], "sizes": [1], "sha256": str(rank) * 64} for rank in range(4)]
    plan = {
        "schema": observation.SCHEMA,
        "launch_id": "fresh-launch",
        "world_size": 4,
        "resume_step": 2,
        "timeout_seconds": 10,
        "receipts": str(receipts),
        "trainer_state": {
            "app.model.weight": {"kind": "tensor", "shape": [4], "dtype": "torch.float32", "chunks": chunks},
            "app.progress.step": {"kind": "scalar", "value": observation.scalar_value(2)},
        },
        "orchestrator_progress": observation.scalar_value({"step": 3, "total_samples": 7}),
    }
    write(prepared / "load-plan.json", plan)
    write(prepared / "plan.json", {"files": {"load-plan.json": resume.pin(prepared / "load-plan.json")}})
    plan["plan_sha256"] = resume.pin(prepared / "load-plan.json")["sha256"]
    for rank in range(4):
        observed = {
            "app.model.weight": {
                "shape": [4],
                "dtype": "torch.float32",
                **chunks[rank],
                "mesh": [0, 1, 2, 3],
                "placements": ["S(0)"],
            },
            "app.progress.step": observation.scalar_value(2),
        }
        observation.write_receipt(
            plan, f"trainer-rank-{rank}", {"status": "matched", "observed": observed, "pid": 200 + rank}
        )
    observation.write_receipt(
        plan, "orchestrator", {"status": "matched", "observed": plan["orchestrator_progress"], "pid": 300}
    )
    processes = [
        {
            "role": role,
            "owned_processes": (
                {str(200 + rank): 1000 + rank for rank in range(4)}
                if role == "trainer"
                else {"300": 2000}
                if role == "orchestrator"
                else {}
            ),
        }
        for role in resume.ROLES
    ]
    return prepared, processes


def test_five_actual_state_receipts_require_coverage_and_owned_worker_pids(loaded):
    prepared, processes = loaded
    accepted = resume.accept_loaded_receipts(prepared, processes)
    assert len(accepted["files"]) == 5


@pytest.mark.parametrize(
    "damage", ["missing", "failed", "wrong_launch", "unowned_pid", "duplicate_pid", "wrong_scalar", "wrong_dtype"]
)
def test_incomplete_or_misbound_loaded_state_receipts_fail(loaded, damage):
    prepared, processes = loaded
    path = prepared / "load-receipts/trainer-rank-1.json"
    row = resume.read_json(path)
    if damage == "missing":
        path.unlink()
    else:
        if damage == "failed":
            row["status"] = "failed"
        elif damage == "wrong_launch":
            row["launch_id"] = "old-launch"
        elif damage == "unowned_pid":
            row["pid"] = 999
        elif damage == "duplicate_pid":
            row["pid"] = 200
        elif damage == "wrong_scalar":
            row["observed"]["app.progress.step"] = observation.scalar_value(1)
        elif damage == "wrong_dtype":
            row["observed"]["app.model.weight"]["dtype"] = "torch.bfloat16"
        write(path, row)
    with pytest.raises(ValueError):
        resume.accept_loaded_receipts(prepared, processes)


def test_changed_load_plan_cannot_be_accepted(loaded):
    prepared, processes = loaded
    path = prepared / "load-plan.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Prepared load plan changed"):
        resume.accept_loaded_receipts(prepared, processes)


def readonly_tree(path):
    for entry in path.rglob("*"):
        entry.chmod(0o555 if entry.is_dir() else 0o444)
    path.chmod(0o555)


@pytest.fixture
def seeded(tmp_path):
    source = tmp_path / "original/trainer"
    source.mkdir(parents=True)
    for name in (".metadata", "__0_0.distcp", "__1_0.distcp", "__2_0.distcp", "__3_0.distcp"):
        (source / name).write_bytes(name.encode())
    progress = tmp_path / "original/orchestrator/progress.pt"
    progress.parent.mkdir()
    progress.write_bytes(b"owned original progress")
    namespace = tmp_path / "fresh"
    _, copied, orchestrator = resume.checkpoint_paths(namespace)
    shutil.copytree(source, copied)
    copied_progress = orchestrator / "checkpoints/step_2/orchestrator/progress.pt"
    copied_progress.parent.mkdir(parents=True)
    shutil.copyfile(progress, copied_progress)
    for folder in (source, progress.parent, copied, copied_progress.parent):
        readonly_tree(folder)
    request = {
        "namespace": str(namespace),
        "original_checkpoint": {
            "trainer": str(source),
            "trainer_files": {path.name: resume.pin(path) for path in source.iterdir()},
            "orchestrator": str(progress),
            "orchestrator_pin": resume.pin(progress),
        },
    }
    yield request
    for folder in (source, progress.parent, copied, copied_progress.parent):
        if folder.exists():
            folder.chmod(0o755)


def test_only_byte_identical_unlinked_checkpoint_seed_is_permitted(seeded):
    before = resume.verify_original(seeded)
    resume.verify_seed(seeded, pristine=True)
    assert resume.verify_original(seeded) == before


@pytest.mark.parametrize("damage", ["old_transport", "empty_control", "hardlink", "writable", "changed"])
def test_linked_mutable_or_polluted_seed_is_rejected(seeded, damage):
    trainer, copied, orchestrator = resume.checkpoint_paths(seeded["namespace"])
    payload = copied / "__0_0.distcp"
    if damage == "old_transport":
        path = orchestrator / "rollouts/old.json"
        path.parent.mkdir(parents=True)
        path.write_text("old")
    elif damage == "empty_control":
        (orchestrator / "control").mkdir()
    elif damage == "hardlink":
        copied.chmod(0o755)
        payload.unlink()
        os.link(Path(seeded["original_checkpoint"]["trainer"]) / payload.name, payload)
        copied.chmod(0o555)
    elif damage == "writable":
        payload.chmod(0o644)
    else:
        payload.chmod(0o644)
        payload.write_bytes(b"wrong")
        payload.chmod(0o444)
    with pytest.raises(ValueError):
        resume.verify_seed(seeded, pristine=True)


def test_post_failure_progress_copy_is_still_verified(seeded):
    _, _, orchestrator = resume.checkpoint_paths(seeded["namespace"])
    path = orchestrator / "checkpoints/step_2/orchestrator/progress.pt"
    path.chmod(0o644)
    path.write_bytes(b"overwritten by failed teardown")
    path.chmod(0o444)
    with pytest.raises(ValueError, match="Copied Progress bytes differ"):
        resume.verify_seed(seeded, pristine=False)


def test_observation_plan_and_pin_reach_every_native_role(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith(
            ("PRIME_RL_NATIVE_BF16_", "PRIME_RL_PARITY_", "PRIME_RL_EXACT_", "PRIME_RL_CHECKPOINT_OBSERVATION_")
        ):
            monkeypatch.delenv(key)
    write(tmp_path / "load-plan.json", {"fixture": True})
    monkeypatch.setenv("PYTHONPATH", "/unrelated-old-source/src")
    request = {
        "role_environment": {role: {} for role in resume.ROLES},
        "runtime": {"pythonpath": ["/selected-runtime/deps"]},
    }
    envs = resume.role_environments(request, tmp_path)
    for role in resume.ROLES:
        assert envs[role][observation.PLAN_ENV] == str(tmp_path / "load-plan.json")
        assert envs[role][observation.PIN_ENV] == resume.pin(tmp_path / "load-plan.json")["sha256"]
        assert envs[role]["PYTHONDONTWRITEBYTECODE"] == "1"
        assert "/selected-runtime/deps" in envs[role]["PYTHONPATH"].split(os.pathsep)
        assert str(resume.NATIVE / "envs/language_reward") in envs[role]["PYTHONPATH"].split(os.pathsep)
        assert "/unrelated-old-source/src" not in envs[role]["PYTHONPATH"]


def test_old_load_receipts_fail_before_any_native_role_is_launched(tmp_path):
    receipts = tmp_path / "load-receipts"
    receipts.mkdir()
    resume.require_empty_load_receipts(tmp_path)
    (receipts / "trainer-rank-0.json").write_text("old receipt")
    with pytest.raises(ValueError, match="fresh empty"):
        resume.require_empty_load_receipts(tmp_path)


@pytest.fixture
def baseline_request(tmp_path):
    import tomli_w

    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.configs.trainer import TrainerConfig
    from prime_rl.utils.config import to_toml_dict

    parent = "/released-sft"
    trainer = TrainerConfig.model_validate(
        {
            "max_steps": 4,
            "output_dir": "/old/trainer",
            "enable_token_export": True,
            "model": {
                "name": parent,
                "seq_len": 32768,
                "impl": "hf",
                "attn": "flash_attention_2",
                "optimization_dtype": "float32",
                "reduce_dtype": "float32",
                "optim_cpu_offload": False,
                "fsdp_cpu_offload": False,
            },
            "ckpt": {"interval": 2, "keep_last": 2},
            "optim": {"type": "adamw", "lr": 1e-6},
            "scheduler": {"type": "constant"},
            "weight_broadcast": {"type": "nccl", "port": 29531, "inference_world_size": 2},
        }
    )
    orchestrator = OrchestratorConfig.model_validate(
        {
            "max_steps": 4,
            "batch_size": 32,
            "group_size": 8,
            "max_off_policy_steps": 8,
            "seq_len": 32768,
            "output_dir": "/old/trainer/run_default",
            "model": {"name": parent},
            "renderer": {"name": "default"},
            "train": {
                "sampling": {"max_completion_tokens": 32768},
                "env": [
                    {"id": "math-env", "name": name, "args": {"dataset_name": path}}
                    for name, path in (("english", "/math-en"), ("finnish", "/math-fi"))
                ],
            },
            "ckpt": {"interval": 2, "keep_last": 2},
            "weight_broadcast": {"type": "nccl", "host": "127.0.0.1", "port": 29531, "inference_world_size": 2},
        }
    )
    configs = {"trainer": trainer, "orchestrator": orchestrator}
    for rank in range(2):
        configs[f"policy-{rank}"] = InferenceConfig.model_validate(
            {
                "model": {"name": parent, "dtype": "bfloat16", "max_model_len": 32768},
                "parallel": {"tp": 1, "dp": 1},
                "server": {"port": 8230 + rank},
                "data_parallel_rpc_port": 13370 + rank,
                "weight_broadcast": {"type": "nccl"},
            }
        )
    sources = {}
    for role, config in configs.items():
        path = tmp_path / f"{role}.toml"
        path.write_text(tomli_w.dumps(to_toml_dict(config)))
        sources[role] = {"path": str(path), "pin": resume.pin(path)}
    return {
        "namespace": str(tmp_path / "fresh"),
        "parent_model": parent,
        "baseline_configs": sources,
        "assets": {parent: {}, "/math-en": {}, "/math-fi": {}},
    }


def test_derivation_preserves_science_and_disables_copy_retention(baseline_request):
    before, after = resume.derive_configs(baseline_request)
    for role in ("trainer", "orchestrator"):
        assert after[role].ckpt.resume_step == 2
        assert after[role].max_steps == 4
        assert after[role].ckpt.keep_last is None
        assert after[role].ckpt.keep_interval is None
        left, right = before[role].model_dump(mode="json"), after[role].model_dump(mode="json")
        for config in (left, right):
            config.pop("output_dir")
            for key in ("resume_step", "keep_last", "keep_interval"):
                config["ckpt"].pop(key)
            if role == "orchestrator":
                config["log"].pop("level")
        assert left == right
    for role in ("policy-0", "policy-1"):
        assert before[role] == after[role]


def test_unpinned_dataset_cannot_enter_resume(baseline_request):
    baseline_request["assets"].pop("/math-fi")
    with pytest.raises(ValueError, match="Every native dataset"):
        resume.derive_configs(baseline_request)


def test_changed_baseline_config_does_not_silently_change_resume(baseline_request):
    path = Path(baseline_request["baseline_configs"]["trainer"]["path"])
    path.write_text(path.read_text() + "\n# accidental edit\n")
    with pytest.raises(ValueError, match="Baseline config changed"):
        resume.derive_configs(baseline_request)


def test_all_native_role_configs_roundtrip_without_changing_explicit_none(baseline_request, tmp_path):
    from prime_rl.configs.trainer import TrainerConfig

    _, derived = resume.derive_configs(baseline_request)
    assert type(derived["trainer"].model).model_fields["compile"].default is not None
    raw = derived["trainer"].model_dump(mode="json")
    raw["model"]["compile"] = None
    derived["trainer"] = TrainerConfig.model_validate(raw)
    for role, config in derived.items():
        path = tmp_path / f"derived-{role}.toml"
        assert resume.write_config(path, config)["roundtrip_equal"] is True
        assert resume.read_validated_config(path, config).model_dump(mode="json") == config.model_dump(mode="json")
    assert resume.read_validated_config(tmp_path / "derived-trainer.toml", derived["trainer"]).model.compile is None
    path = tmp_path / "derived-trainer.toml"
    path.write_text(path.read_text().replace('compile = "None"\n', ""))
    with pytest.raises(ValueError, match="Serialized role config differs"):
        resume.read_validated_config(path, derived["trainer"])


def test_serialized_science_drift_is_rejected(baseline_request, tmp_path):
    _, derived = resume.derive_configs(baseline_request)
    path = tmp_path / "derived.toml"
    resume.write_config(path, derived["trainer"])
    path.write_text(path.read_text().replace("max_steps = 4", "max_steps = 5"))
    with pytest.raises(ValueError, match="Serialized role config differs"):
        resume.read_validated_config(path, derived["trainer"])


def test_derived_trace_path_under_prior_output_is_rejected(baseline_request):
    from prime_rl.configs.trainer import TrainerConfig

    config = resume.pinned_configs(baseline_request)["trainer"]
    raw = config.model_dump(mode="json")
    raw["trace_path"] = str(config.output_dir / "traces")
    source = baseline_request["baseline_configs"]["trainer"]
    path = Path(source["path"])
    path.unlink()
    resume.write_config(path, TrainerConfig.model_validate(raw))
    source["pin"] = resume.pin(path)
    with pytest.raises(ValueError, match="prior output path at trainer.trace_path"):
        resume.derive_configs(baseline_request)


def test_prior_output_guard_keeps_external_assets_and_prefix_siblings_valid():
    resume.reject_prior_output_paths({"model": "/released/model", "data": "/old/trainer-data"}, ["/old/trainer"])
    with pytest.raises(ValueError, match="prior output path"):
        resume.reject_prior_output_paths({"args": ["--trace=/old/trainer/logs"]}, ["/old/trainer"])
