"""Real tiny CPU DCP files exercise the scalar reader and its refusal paths."""

import ast
import hashlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import inspect_optimizer
import pytest
import tomli_w
import torch
from inspect_optimizer import inspect
from torch.distributed.checkpoint import load, save
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict


def native_cosine(optimizer, steps, warmup, min_lr=1.5e-7):
    # Execute the native pure constructor without importing unrelated GPU optimizer dependencies.
    path = Path(__file__).resolve().parents[3] / "src/prime_rl/trainer/scheduler.py"
    function = next(node for node in ast.parse(path.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "setup_cosine_scheduler")
    namespace = {**vars(torch.optim.lr_scheduler), "Optimizer": torch.optim.Optimizer}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[function.name](optimizer, steps, warmup, 4e-7, min_lr)


def checkpoint(tmp_path, change=lambda state: None, *, steps=7, warmup=0, resume_step=None, min_lr=1.5e-7, groups=1):
    def make_optimizer(model):
        parameters = model.parameters() if groups == 1 else [{"params": [model.weight]}, {"params": [model.bias]}]
        return torch.optim.AdamW(parameters, lr=4e-7)

    model = torch.nn.Linear(2, 2)
    optimizer = make_optimizer(model)
    scheduler = native_cosine(optimizer, steps, warmup, min_lr)
    for step in range(1, steps + 1):
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        if step == resume_step:
            weights, optimizers = get_state_dict(model, [optimizer])
            saved = {"app": {"model": weights, "optimizers": optimizers,
                             "scheduler": scheduler.state_dict(), "progress": {"step": step}}}
            source = tmp_path / "source" / f"step_{step}" / "trainer"
            save(saved, checkpoint_id=source)
            (tmp_path / "saved-scheduler.json").write_text(json.dumps(scheduler.state_dict()))
            model = torch.nn.Linear(2, 2)
            optimizer = make_optimizer(model)
            scheduler = native_cosine(optimizer, steps, warmup, min_lr)
            weights, optimizers = get_state_dict(model, [optimizer])
            restored = {"app": {"model": weights, "optimizers": optimizers,
                                "scheduler": scheduler.state_dict(), "progress": {"step": 0}}}
            load(restored, checkpoint_id=source)
            set_state_dict(model, [optimizer], model_state_dict=restored["app"]["model"],
                           optim_state_dict=restored["app"]["optimizers"])
            scheduler.load_state_dict(restored["app"]["scheduler"])
            assert restored["app"]["progress"]["step"] == scheduler.last_epoch == step
    weights, optimizers = get_state_dict(model, [optimizer])
    state = {
        "app": {
            "model": weights,
            "optimizers": optimizers,
            "scheduler": scheduler.state_dict(),
            "progress": {"step": steps},
        }
    }
    change(state)
    target = tmp_path / "checkpoints" / f"step_{steps}" / "trainer"
    save(state, checkpoint_id=target)
    config = tmp_path / "rl.toml"
    config.write_text(f"""max_steps = {steps}
[trainer]
max_steps = {steps}
[trainer.optim]
type = "adamw"
lr = 4e-7
[trainer.ckpt]
weights_only = false
[trainer.scheduler]
type = "cosine"
warmup_steps = {warmup}
min_lr = {min_lr}
""")
    return target, config


def recovery_manifest(tmp_path, config, step=3):
    """Synthetic producer metadata for the fixture's actual saved CPU interval."""
    from prime_rl.utils.recovery_plan import digest, science

    def pin(path):
        return {"path": str(path), "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    def inventory(path):
        files = {p.relative_to(path).as_posix(): {k: v for k, v in pin(p).items() if k != "path"}
                 for p in path.rglob("*") if p.is_file()}
        return {"kind": "directory", "inventory": {"directory": str(path), "files": files,
                                                    "content_sha256": digest(files)}}

    source = tmp_path / "source" / f"step_{step}" / "trainer"
    state = json.loads((tmp_path / "saved-scheduler.json").read_text())
    artifact = inventory(source)
    file = {"kind": "file", "pin": pin(config)}
    inputs = {"cpu-fixture": {"sources": [file], "data": [file], "data_identity": "verified_local_bytes",
                              "coverage": "caller_declared", "attestation": "Synthetic metadata fixture"}}
    trainer = {"event": "trainer_recovery_checkpoint_saved", "host": "cpu", "pid": 1,
               "payload": {"step": step, "rank": 0, "world_size": 1, "checkpoint": artifact,
                           "evidence": {"progress": {"step": step}, "scheduler_last_epoch": step,
                                        "optimizer_steps": [step], "optimizer_state_count": 2,
                                        "scheduler_state_sha256": digest(state)}}}
    trainer["receipt"] = digest(trainer)
    orchestrator = {"event": "orchestrator_recovery_checkpoint_saved", "host": "cpu", "pid": 2,
                    "payload": {"step": step}}
    orchestrator["receipt"] = digest(orchestrator)
    document = {"schema_version": 1, "inputs": inputs,
                "restore": {"schema_version": 1, "step": step, "inputs": inputs,
                            "trainer": {"artifact": artifact, "receipt": trainer},
                            "orchestrator": {"artifact": file, "receipt": orchestrator}, "rng": file,
                            "science": {**science({"trainer": tomllib.loads(config.read_text())["trainer"]}),
                                        "deployment": {"type": "multi_node"}},
                            "env_info": {"cpu-fixture": {"num_tasks": 1}}, "lifecycles": [pin(config)],
                            "limits": ["Synthetic producer metadata; actual CPU checkpoint save/load."],
                            "source": {"directory": str(source), "observation_id": "synthetic-cpu",
                                       "report": pin(config), "handoff": pin(config), "launch": pin(config),
                                       "native_source_sha256": "0" * 64, "runtime": {},
                                       "journals": artifact["inventory"]}}}
    path = tmp_path / "recovery.json"
    path.write_text(json.dumps(document))
    return path


@pytest.mark.parametrize("warmup", [0, 1, 3, 5, 10])
@pytest.mark.parametrize("resumed", [False, True])
def test_absolute_eight_update_scheduler_and_real_dcp_restore(tmp_path, warmup, resumed):
    target, config = checkpoint(tmp_path, steps=8, warmup=warmup, resume_step=3 if resumed else None)
    manifest = recovery_manifest(tmp_path, config) if resumed else None
    report = inspect(target, config, recovery_manifest=manifest)
    assert report["all_optimizer_counters_equal"] == report["absolute_final_step"] == 8
    assert report["scheduler"]["warmup_steps"] == warmup
    assert report["declared_initial_step"] == (3 if resumed else None)
    assert report["updates_since_declared_initial_step"] == (5 if resumed else None)
    if warmup == 10:
        assert report["scheduler"]["final_learning_rates"] == pytest.approx([3.5e-7])


@pytest.mark.parametrize("fault", ["science", "step", "counter", "scheduler", "manifest_digest", "warmup_state", "boolean_count"])
def test_recovery_or_nested_scheduler_mismatch_refused(tmp_path, fault):
    def change(value):
        if fault == "warmup_state":
            value["app"]["scheduler"]["_schedulers"][0]["last_epoch"] -= 1

    target, config = checkpoint(tmp_path, change, steps=8, warmup=10, resume_step=3)
    manifest = recovery_manifest(tmp_path, config)
    document = json.loads(manifest.read_text())
    retained = document["restore"]
    receipt = retained["trainer"]["receipt"]
    if fault == "science":
        retained["science"]["trainer"]["scheduler"]["warmup_steps"] = 9
    elif fault == "step":
        retained["step"] = 8
    elif fault == "counter":
        receipt["payload"]["evidence"]["optimizer_steps"] = [2]
    elif fault == "scheduler":
        receipt["payload"]["evidence"]["scheduler_state_sha256"] = "0" * 64
    elif fault == "manifest_digest":
        receipt["receipt"] = "0" * 64
    elif fault == "boolean_count":
        receipt["payload"]["evidence"]["optimizer_state_count"] = True
    if fault in {"counter", "scheduler", "boolean_count"}:
        from prime_rl.utils.recovery_plan import digest
        receipt["receipt"] = digest({key: value for key, value in receipt.items() if key != "receipt"})
    manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        inspect(target, config, recovery_manifest=manifest)


@pytest.mark.parametrize("authored", [None, "None", 3])
def test_native_null_and_authored_resume_remain_explicit(tmp_path, authored):
    target, config = checkpoint(tmp_path, steps=8, warmup=10, resume_step=3)
    document = tomllib.loads(config.read_text())
    if authored is not None:
        document["trainer"]["ckpt"]["resume_step"] = authored
    config.write_text(tomli_w.dumps(document))
    report = inspect(target, config)
    assert report["declared_initial_step"] == (3 if authored == 3 else None)
    assert report["all_optimizer_counters_equal"] == 8


def test_zero_decay_horizon_is_not_silently_rewritten(tmp_path):
    target, config = checkpoint(tmp_path, steps=8, warmup=10)
    document = tomllib.loads(config.read_text())
    document["trainer"]["scheduler"]["warmup_steps"] = 8
    config.write_text(tomli_w.dumps(document))
    with pytest.raises(ValueError, match="zero decay duration"):
        inspect(target, config)
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(()))], lr=4e-7)
    scheduler = native_cosine(optimizer, 8, 8)
    with pytest.raises(ZeroDivisionError):
        for _ in range(8):
            optimizer.step()
            scheduler.step()


@pytest.mark.parametrize("fault", ["progress", "learning_rate"])
def test_boolean_scalars_are_not_native_numeric_state(tmp_path, fault):
    def change(value):
        if fault == "progress":
            value["app"]["progress"]["step"] = True
        else:
            value["app"]["optimizers"]["param_groups"][0]["lr"] = False

    target, config = checkpoint(tmp_path, change, steps=1, min_lr=0)
    with pytest.raises(ValueError, match="Progress step|learning rate"):
        inspect(target, config)


def test_scalar_cli_cannot_write_inside_checkpoint(tmp_path):
    target, config = checkpoint(tmp_path)
    output = target / "audit.json"
    result = subprocess.run([sys.executable, str(Path(inspect_optimizer.__file__)), "--checkpoint", str(target),
                             "--config", str(config), "--output", str(output)], capture_output=True, text=True)
    assert result.returncode != 0 and "outside model artifacts" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("warmup", [3, 10])
def test_zero_minimum_and_multiple_groups_restore_native_schedule(tmp_path, warmup):
    target, config = checkpoint(tmp_path, steps=8, warmup=warmup, resume_step=3, min_lr=0, groups=2)
    manifest = recovery_manifest(tmp_path, config)
    report = inspect(target, config, recovery_manifest=manifest)
    assert report["all_optimizer_counters_equal"] == 8
    assert len(report["scheduler"]["final_learning_rates"]) == 2
    assert report["recovery"]["recovery_plan_sha256"]


def test_coherent_manifest_at_horizon_is_refused_by_auditor_bound(tmp_path):
    from prime_rl.utils.recovery_plan import digest, validate_document

    target, config = checkpoint(tmp_path, steps=8, warmup=10, resume_step=3)
    manifest = recovery_manifest(tmp_path, config)
    document = json.loads(manifest.read_text())
    document["restore"]["step"] = 8
    for role in ("trainer", "orchestrator"):
        receipt = document["restore"][role]["receipt"]
        receipt["payload"]["step"] = 8
        receipt["receipt"] = digest({k: v for k, v in receipt.items() if k != "receipt"})
    validate_document(document)
    manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="earlier native restore step"):
        inspect(target, config, recovery_manifest=manifest)


def test_original_effective_toml_nulls_preserved_and_sparse_replacement_refused(tmp_path):
    target, config = checkpoint(tmp_path, steps=8, warmup=10, resume_step=3)
    document = tomllib.loads(config.read_text())
    document["trainer"]["ckpt"].update(resume_step="None", skip_progress=False, skip_scheduler=False, skip_optimizer=False)
    document["trainer"]["optim"]["weight_decay"] = 0.01
    config.write_text(tomli_w.dumps(document))
    manifest = recovery_manifest(tmp_path, config)
    assert inspect(target, config, recovery_manifest=manifest)["declared_initial_step"] == 3
    # Native seal reads the effective TOML bytes, including explicit None strings.
    del document["trainer"]["optim"]["weight_decay"]
    config.write_text(tomli_w.dumps(document))
    with pytest.raises(ValueError, match="original trainer.effective.toml"):
        inspect(target, config, recovery_manifest=manifest)


@pytest.mark.parametrize("standalone", [False, True])
def test_seven_actual_cpu_updates_and_no_model_tensor_read(tmp_path, standalone):
    target, config = checkpoint(tmp_path)
    if standalone:
        document = tomllib.loads(config.read_text())["trainer"]
        document["model"] = {"impl": "hf"}
        config.write_text(tomli_w.dumps(document))
    report = inspect(target, config)
    assert report["all_optimizer_counters_equal"] == 7
    assert report["optimizer_counter_count"] == 2
    assert report["all_declared_optimizer_parameters_covered"] is True
    assert report["full_checkpoint_stable_marker_present"] is False
    assert not any(row["key"].startswith("app.model.") for row in report["records"])
    assert report["classification"] == "UNQUALIFIED_DIAGNOSTIC"
    assert report["release_eligible"] is report["descendant_reuse_allowed"] is False


@pytest.mark.parametrize("value", [6.0, 8.0, float("nan"), float("inf"), torch.tensor([7.0, 7.0])])
def test_partial_nonfinite_and_nonscalar_counter_refused(tmp_path, value):
    def change(state):
        state["app"]["optimizers"]["state"]["weight"]["step"] = torch.as_tensor(value)

    target, config = checkpoint(tmp_path, change)
    with pytest.raises(ValueError, match="counter"):
        inspect(target, config)


@pytest.mark.parametrize(
    "fault", ["counter_missing", "extra_counter", "member_missing", "duplicated_member", "scheduler", "progress"]
)
def test_inconsistent_saved_state_refused(tmp_path, fault):
    def change(state):
        app = state["app"]
        optimizers = app["optimizers"]
        if fault == "counter_missing":
            del optimizers["state"]["bias"]["step"]
        elif fault == "extra_counter":
            optimizers["state"]["foreign"] = {"step": torch.tensor(7.0)}
        elif fault == "member_missing":
            optimizers["param_groups"][0]["params"].remove("bias")
        elif fault == "duplicated_member":
            optimizers["param_groups"][0]["params"].append("bias")
        elif fault == "scheduler":
            app["scheduler"]["last_epoch"] = 6
        elif fault == "progress":
            app["progress"]["step"] = 6

    target, config = checkpoint(tmp_path, change)
    with pytest.raises(ValueError):
        inspect(target, config)


@pytest.mark.parametrize("fault", ["missing_shard", "partial_shard", "missing_metadata"])
def test_incomplete_checkpoint_refused(tmp_path, fault):
    target, config = checkpoint(tmp_path)
    if fault == "missing_metadata":
        (target / ".metadata").unlink()
    else:
        shard = next(target.glob("*.distcp"))
        if fault == "missing_shard":
            shard.unlink()
        else:
            with shard.open("r+b") as stream:
                stream.truncate(shard.stat().st_size - 1)
    with pytest.raises((ValueError, FileNotFoundError)):
        inspect(target, config)
