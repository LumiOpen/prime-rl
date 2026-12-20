"""Prepared native lifecycle, real CPU process shims, and fail-closed completion joins."""

import copy
import json
import os
import sys
import tomllib
from pathlib import Path

import pytest
import tomli_w

from prime_rl.utils import run_prepared as prepared
from prime_rl.utils.prepare_rl import prepare


@pytest.fixture
def bundle(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "model.safetensors").write_bytes(b"cpu test fixture, not model weights")
    (parent / "config.json").write_text('{"model_type":"qwen3"}')
    (parent / "tokenizer.json").write_text("{}")
    science = {
        "model": {"name": "${POLICY}"},
        "max_steps": 2,
        "seq_len": 128,
        "weight_broadcast": {"type": "filesystem"},
        "ckpt": {},
        "trainer": {
            "model": {"impl": "hf", "attn": "flash_attention_2"},
            "optim": {"lr": 4e-7},
            "enable_token_export": True,
        },
        "orchestrator": {
            "batch_size": 8,
            "group_size": 2,
            "renderer": {"name": "default"},
            "train": {"env": [{"id": "reverse-text"}]},
        },
        "inference": {"weight_update_consistency": "request_drain", "enable_fp32_lm_head": False},
    }
    site = {"deployment": {"type": "single_node", "num_train_gpus": 1, "num_infer_gpus": 1}}
    paths = [tmp_path / name for name in ("science.toml", "bindings.json", "site.toml")]
    paths[0].write_text(tomli_w.dumps(science))
    paths[1].write_text(json.dumps({"POLICY": str(parent)}))
    paths[2].write_text(tomli_w.dumps(site))
    output = tmp_path / "prepared"
    prepare(*paths, output, pin_parent=True)
    return output, parent, paths


def test_prepared_parent_and_native_configuration_are_pinned(bundle):
    output, parent, _ = bundle
    report = prepared.prepare_run(output)
    assert report["parent"] == prepared.inventory(parent)
    assert report["configured"]["max_steps"] == 2
    assert report["configured"]["trainer_ranks"] == [0]
    assert report["readback_config"] is None
    assert report["qualification"] == "unassessed"
    assert not report["qualified"] and not report["optimizer_completion_verified"]
    assert not (output / "run").exists()


def test_exported_native_source_needs_no_git_checkout(tmp_path, monkeypatch):
    root = tmp_path / "native"
    module = root / "src/prime_rl/utils/run_prepared.py"
    module.parent.mkdir(parents=True)
    module.write_text("# source fixture\n")
    (root / "packages").mkdir()
    (root / "pyproject.toml").write_text("[project]\n")
    (root / "uv.lock").write_text("version = 1\n")
    monkeypatch.setattr(prepared, "__file__", str(module))
    before = prepared.source_inventory()
    assert before["git_commit"] is None
    assert before["files"]["src/prime_rl/utils/run_prepared.py"]["sha256"] == prepared.sha(module)
    (module.parent / "extra.py").write_text("# newly added source\n")
    assert before["content_sha256"] != prepared.source_inventory()["content_sha256"]
    outside = tmp_path / "outside.py"
    outside.write_text("# outside checkout\n")
    (module.parent / "escape.py").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        prepared.source_inventory()


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_cli_prints_concise_receipt_pointer_not_large_inventories(bundle, monkeypatch, capsys, status):
    output, _, _ = bundle
    report = prepared.prepare_run(output)
    report["status"] = status
    report["failure"] = None if status == "completed" else "retained failure"
    monkeypatch.setattr(prepared, "run", lambda directory, timeout: report)
    monkeypatch.setattr(sys, "argv", ["run_prepared", str(output), "--timeout-seconds", "30"])
    if status == "failed":
        with pytest.raises(SystemExit) as error:
            prepared.main()
        assert error.value.code == 1
    else:
        prepared.main()
    summary = json.loads(capsys.readouterr().out)
    assert summary["completion_report"] == str(output / "run-completion.json")
    assert summary["status"] == status and summary["qualified"] is False
    assert "files" not in summary and "source" not in summary


@pytest.mark.parametrize("change", ["weight", "tokenizer", "extra", "config", "effective", "relocate", "existing"])
def test_preflight_refuses_changed_assets_and_existing_outputs(bundle, change, tmp_path):
    output, parent, _ = bundle
    if change in {"weight", "tokenizer"}:
        name = "model.safetensors" if change == "weight" else "tokenizer.json"
        (parent / name).write_text("changed")
    elif change == "extra":
        (parent / "extra.json").write_text("{}")
    elif change in {"config", "effective"}:
        name = "rl.toml" if change == "config" else "rl.effective.toml"
        with (output / name).open("a") as stream:
            stream.write("\n# changed\n")
    elif change == "relocate":
        output.rename(tmp_path / "moved")
        output = tmp_path / "moved"
    else:
        (output / "run").mkdir()
    with pytest.raises(ValueError):
        prepared.prepare_run(output)
    assert not (output / "run-completion.json").exists()


def test_configuration_only_preparation_still_works_but_requires_parent_for_launch(bundle):
    output, _, paths = bundle
    new = output.parent / "offline"
    prepare(*paths, new)
    with pytest.raises(ValueError, match="--pin-parent"):
        prepared.prepare_run(new)


def test_component_owned_filesystem_config_uses_resolved_native_values(bundle):
    output, _, paths = bundle
    science = tomllib.loads(paths[0].read_text())
    broadcast = science.pop("weight_broadcast")
    for component in ("trainer", "inference", "orchestrator"):
        science[component]["weight_broadcast"] = broadcast
    paths[0].write_text(tomli_w.dumps(science))
    new = output.parent / "component-owned"
    prepare(*paths, new, pin_parent=True)
    report = prepared.prepare_run(new)
    assert report["configured"]["max_steps"] == 2


@pytest.mark.parametrize("field", ["num_train_gpus", "num_infer_gpus"])
def test_empty_component_gpu_allocation_fails_before_launch(bundle, field):
    output, _, paths = bundle
    site = tomllib.loads(paths[2].read_text())
    site["deployment"][field] = 0
    paths[2].write_text(tomli_w.dumps(site))
    new = output.parent / "empty-allocation"
    with pytest.raises(ValueError):
        prepare(*paths, new, pin_parent=True)
        prepared.prepare_run(new)
    assert not (new / "run-completion.json").exists()


def test_fp32_readback_is_native_derived_and_pinned_before_training(bundle):
    output, _, paths = bundle
    science = tomllib.loads(paths[0].read_text())
    science["trainer"]["model"].update(compute_dtype="float32", attn="eager", compile="None", ep=1)
    science["trainer"]["matmul_precision"] = "highest"
    science["inference"].update(preserve_hf_qwen3_ops=True)
    science["inference"]["model"] = {"dtype": "float32", "enforce_eager": True}
    science["inference"]["vllm_extra"] = {"model_impl": "transformers", "attention_backend": "TRITON_ATTN"}
    science["env_vars"] = {"TRITON_F32_DEFAULT": "ieee", "SCOPE_TEST": "common"}
    science["inference"]["env_vars"] = {"SCOPE_TEST": "inference"}
    paths[0].write_text(tomli_w.dumps(science))
    new = output.parent / "fp32"
    prepare(*paths, new, pin_parent=True)
    report = prepared.prepare_run(new)
    assert report["readback_config"] == prepared.pin(new / "final-readback.toml")
    assert report["readback_scope"] == "native_fp32_final_export_readback"
    effective = tomllib.loads((new / "rl.effective.toml").read_text())
    expected = effective["inference"]
    expected["env_vars"] = {**effective["env_vars"], **expected["env_vars"]}
    assert tomllib.loads((new / "final-readback.toml").read_text()) == expected


@pytest.mark.parametrize("steps", [1, 2])
def test_native_bf16_preparation_retains_opt_in_and_rejects_impossible_horizon(bundle, steps):
    output, _, paths = bundle
    science = tomllib.loads(paths[0].read_text())
    options = dict(
        provider_sha256="a" * 64,
        interface_sha256="b" * 64,
        trainer_runtime_sha256="c" * 64,
        sampler_runtime_sha256="d" * 64,
        blas_preference="cublas",
        sampler_linear="torch",
    )
    science["max_steps"] = steps
    science["trainer"]["native_bf16"] = options
    science["trainer"]["model"]["compile"] = "None"
    science["inference"].update(
        native_bf16=options,
        preserve_hf_qwen3_ops=True,
        enable_fp32_lm_head=True,
        enable_prefix_caching=False,
        model={"dtype": "bfloat16", "enforce_eager": True},
        vllm_extra={"model_impl": "transformers", "attention_backend": "TRITON_ATTN", "enable_chunked_prefill": False},
    )
    paths[0].write_text(tomli_w.dumps(science))
    new = output.parent / "native-bf16"
    prepare(*paths, new, pin_parent=True)
    if steps == 1:
        with pytest.raises(ValueError, match="at least two steps"):
            prepared.prepare_run(new)
        assert not (new / "run").exists()
    else:
        report = prepared.prepare_run(new)
        assert report["configured"]["native_bf16"] == options
        assert report["readback_config"] is None and report["qualification"] == "unassessed"


@pytest.mark.parametrize(
    "key",
    ["PRIME_RL_SUPERVISOR_ID", "PRIME_RL_OBSERVATION_ID", "PRIME_RL_PORT_BASE", "PRIME_RL_PARITY_RUN", "PYTHON_EXEC"],
)
def test_inherited_controls_are_not_silently_reused(bundle, monkeypatch, key):
    monkeypatch.setenv(key, "inherited")
    with pytest.raises(ValueError, match="remove"):
        prepared.prepare_run(bundle[0])


@pytest.mark.parametrize(
    "key",
    [
        "PATH",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHON_EXEC",
        "PRIME_RL_EXACT_WEIGHT_READBACK_DIR",
        "PRIME_RL_OBSERVATION_UNKNOWN",
    ],
)
def test_authored_runtime_and_diagnostic_redirects_fail_before_launch(bundle, key):
    output, _, paths = bundle
    science = tomllib.loads(paths[0].read_text())
    science["trainer"]["env_vars"] = {key: "foreign-runtime"}
    paths[0].write_text(tomli_w.dumps(science))
    new = output.parent / "redirected"
    prepare(*paths, new, pin_parent=True)
    with pytest.raises(ValueError, match="remove"):
        prepared.prepare_run(new)


def test_missing_token_observation_is_rejected_before_native_launch(bundle):
    output, _, paths = bundle
    science = tomllib.loads(paths[0].read_text())
    science["trainer"]["enable_token_export"] = False
    paths[0].write_text(tomli_w.dumps(science))
    new = output.parent / "no-tokens"
    prepare(*paths, new, pin_parent=True)
    with pytest.raises(ValueError, match="enable_token_export=true"):
        prepared.prepare_run(new)


def test_runtime_rejects_a_module_resolved_outside_selected_checkout(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(prepared.importlib.util, "find_spec", lambda module: SimpleNamespace(origin="/foreign/code.py"))
    with pytest.raises(ValueError, match="outside"):
        prepared.runtime_identity(Path(prepared.__file__).resolve().parents[3])


@pytest.mark.parametrize("field", ["trainer_module", "python_executable", "python_prefix"])
def test_actual_trainer_source_and_interpreter_must_match_selection(field):
    config = {
        "max_steps": 1,
        "trainer_ranks": [0],
        "checkpoint_path": "/checkpoint",
        "export_path": "/export",
        "parent_directory": "/parent",
    }
    runtime = {
        "python_executable": "/python",
        "python_prefix": "/selected-env",
        "module_origins": {"prime_rl.trainer.rl.train": {"path": "/trainer.py", "sha256": "a" * 64, "bytes": 1}},
    }
    rows = rows_for(config)
    rows[0]["payload"].update(
        trainer_module=runtime["module_origins"]["prime_rl.trainer.rl.train"],
        python_executable=runtime["python_executable"],
        python_prefix=runtime["python_prefix"],
    )
    prepared.join_completion(rows, "test", config, runtime)
    rows[0]["payload"][field] = "foreign"
    with pytest.raises(ValueError, match="different trainer source or Python"):
        prepared.join_completion(rows, "test", config, runtime)


def rows_for(configured, identity="test"):
    rows = []
    for rank in configured["trainer_ranks"]:
        events = [("started", {"parent": configured["parent_directory"]})]
        events += [("optimizer_step", {"step": step}) for step in range(1, configured["max_steps"] + 1)]
        events += [
            ("final_checkpoint", {"step": configured["max_steps"], "path": configured["checkpoint_path"]}),
            ("final_export", {"step": configured["max_steps"], "path": configured["export_path"]}),
        ]
        for seq, (event, payload) in enumerate(events):
            rows.append(
                {
                    "event": "prepared_trainer_" + event,
                    "observation_id": identity,
                    "host": "cpu",
                    "pid": rank + 10,
                    "sequence": seq,
                    "receipt": f"rank-{rank}-{seq}",
                    "payload": {"rank": rank, "world_size": len(configured["trainer_ranks"]), **payload},
                }
            )
    return rows


@pytest.mark.parametrize("steps,ranks", [(1, 1), (3, 2), (11, 4)])
def test_completion_uses_configured_horizon_and_all_ranks(steps, ranks):
    config = {
        "max_steps": steps,
        "trainer_ranks": list(range(ranks)),
        "checkpoint_path": "/checkpoint",
        "export_path": "/export",
        "parent_directory": "/parent",
    }
    updates, saves = prepared.join_completion(rows_for(config), "test", config)
    assert len(updates["receipts"]) == steps * ranks
    assert updates["steps"] == steps
    assert len(saves) == ranks


@pytest.mark.parametrize(
    "fault",
    [
        "missing_rank",
        "missing_step",
        "duplicate_step",
        "wrong_step",
        "wrong_owner",
        "wrong_world",
        "wrong_identity",
        "wrong_parent",
        "wrong_export",
        "early_save",
    ],
)
def test_incomplete_or_ambiguous_completion_fails(fault):
    config = {
        "max_steps": 3,
        "trainer_ranks": [0, 1],
        "checkpoint_path": "/checkpoint",
        "export_path": "/export",
        "parent_directory": "/parent",
    }
    rows = rows_for(config)
    if fault == "missing_rank":
        rows = [row for row in rows if row["payload"]["rank"] == 0]
    elif fault == "missing_step":
        rows.pop(2)
    elif fault == "duplicate_step":
        rows.insert(2, copy.deepcopy(rows[1]))
    elif fault == "wrong_step":
        rows[2]["payload"]["step"] = 10
    elif fault == "wrong_owner":
        rows[2]["pid"] += 100
    elif fault == "wrong_world":
        rows[2]["payload"]["world_size"] = 8
    elif fault == "wrong_identity":
        rows[2]["observation_id"] = "other"
    elif fault == "wrong_parent":
        rows[0]["payload"]["parent"] = "/other"
    elif fault == "wrong_export":
        rows[-1]["payload"]["path"] = "/other"
    else:
        rows[-1]["sequence"] = -1
    with pytest.raises(ValueError):
        prepared.join_completion(rows, "test", config)


@pytest.mark.parametrize("fault", [None, "exit", "parent", "config", "export", "missing_step"])
def test_shim_process_uses_real_supervisor_and_native_observer(bundle, monkeypatch, tmp_path, fault):
    output, _, _ = bundle
    report = prepared.prepare_run(output)
    script = tmp_path / "shim.py"
    script.write_text("""
import json, os, subprocess, sys, uuid
from pathlib import Path
from test_rl_observation import model_worker, record_request, record_batch, sample
from prime_rl.utils import rl_observation as obs
report = json.loads(Path(sys.argv[1]).read_text())
fault = sys.argv[2]
root = Path(report["prepared"]["directory"])
os.chdir(root)
worker, model, source = model_worker(root)
state = obs.worker_state(worker)
engine = str(uuid.uuid4())
physical = {"rank": 0, "tensor_parallel_size": 1, "generation": 0,
            "checkpoint_sha256": state["checkpoint"]["content_sha256"],
            "weight_dir": state["checkpoint"]["directory"], "reload_id": None, "complete": True, "owner": engine}
initial = obs.emit("request_consistency_initialized", engine_id=engine,
                   weight_update_consistency="request_drain", workers=[physical], observed_workers=[state])
common = {"rank": 0, "world_size": 1}
obs.emit("prepared_trainer_started", parent=report["parent"]["directory"],
         trainer_module=report["runtime"]["module_origins"]["prime_rl.trainer.rl.train"],
         python_executable=report["runtime"]["python_executable"],
         python_prefix=report["runtime"]["python_prefix"], **common)
for step in range(1, report["configured"]["max_steps"] + 1):
    record_request(worker, sample(), identity=f"request-{step}", consistency={
        "weight_update_consistency": "request_drain", "consistency_generation": 0, "consistency_engine_id": engine})
    record_batch(step, [sample()])
    if not (fault == "missing_step" and step == 2):
        obs.emit("prepared_trainer_optimizer_step", step=step, **common)
for kind, key in [("checkpoint", "checkpoint_path"), ("export", "export_path")]:
    path = Path(report["configured"][key])
    path.mkdir(parents=True)
    if kind == "checkpoint":
        (path / ".metadata").write_bytes(b"shim metadata")
        (path / "rank0.distcp").write_bytes(b"shim checkpoint")
    else:
        (path / "model.safetensors").write_bytes(b"shim export")
        (path / "config.json").write_text('{}')
    obs.emit("prepared_trainer_final_" + kind, step=report["configured"]["max_steps"], path=str(path), **common)
close_id = str(uuid.uuid4())
receipt = obs.emit("request_consistency_closed", engine_id=engine, close_id=close_id, generation=0,
                   previous_reload_receipt=initial, weight_update_consistency="request_drain")
ack = {"engine_id": engine, "close_id": close_id, "generation": 0, "closure_receipt": receipt}
subprocess.run([sys.executable, "-c", "import json,sys; from prime_rl.utils.rl_observation import emit; "
                "emit('request_consistency_close_acknowledged', **json.loads(sys.argv[1]))", json.dumps(ack)], check=True)
if fault == "parent":
    (Path(report["parent"]["directory"]) / "model.safetensors").write_bytes(b"changed parent")
elif fault == "config":
    Path(report["prepared"]["submitted_config"]["path"]).write_text("changed config")
elif fault == "export":
    (Path(report["configured"]["export_path"]) / "model.safetensors").unlink()
elif fault == "exit":
    sys.exit(9)
""")
    fixture = tmp_path / "fixture.json"
    fixture.write_text(json.dumps(report))
    real_supervise = prepared.supervise

    def shim_supervise(command, *args, **kwargs):
        assert command[1:4] == ["-m", "prime_rl.entrypoints.rl", "@"]
        kwargs["env"]["PYTHONPATH"] = str(Path(__file__).parent.resolve()) + os.pathsep + os.environ["PYTHONPATH"]
        kwargs["poll_interval"] = 0.01
        return real_supervise([sys.executable, str(script), str(fixture), str(fault)], *args, **kwargs)

    # The shim executes ordinary native observation helpers and the actual process supervisor.
    monkeypatch.setattr(prepared, "supervise", shim_supervise)
    monkeypatch.setattr(prepared, "prepare_run", lambda directory: report)
    result = prepared.run(output, 30)
    if fault is not None:
        assert result["status"] == "failed"
        assert result["failure"]
        assert result["qualified"] is False
        assert json.loads((output / "run-completion.json").read_text()) == result
        lifecycle = json.loads((output / "run-lifecycle.json").read_text())
        assert lifecycle["owned_processes_stopped"] is True
        return
    assert result["status"] == "completed", result["failure"]
    assert result["updates"]["steps"] == 2
    assert result["observation"]["samples_from_observed_trainer_reload"] == 0
    assert result["observation"]["request_consistency"]["terminal_acknowledgement_receipt"]
    assert result["artifacts"]["export"]["directory"] == report["configured"]["export_path"]
    assert result["qualified"] is False and result["optimizer_completion_verified"] is False
    assert json.loads((output / "run-completion.json").read_text()) == result
