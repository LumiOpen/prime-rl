"""Real native preparation, ownership and readiness with simulated GPU/model work."""

import copy
import json
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from prime_rl.utils import run_cohort
from prime_rl.utils.run_prepared_components import prepare_component_run
from tests.unit.test_component_plan import documents, native_config_documents, prepare_documents  # noqa: F401


@pytest.fixture
def prepared_cohort(documents, tmp_path):  # noqa: F811
    native_config_documents(
        documents,
        {
            "provider_sha256": "a" * 64,
            "interface_sha256": "b" * 64,
            "trainer_runtime_sha256": "c" * 64,
            "sampler_runtime_sha256": "d" * 64,
            "blas_preference": "cublas",
            "sampler_linear": "torch",
        },
    )
    for name in ("trainer", "orchestrator"):
        documents[name]["weight_broadcast"] = {
            "type": "nccl",
            "host": "trainer-zero",
            "port": 29501,
            "inference_world_size": 2,
            "timeout": 1200,
            "quantize_in_weight_transfer": False,
        }
    documents["inference"]["weight_broadcast"] = {"type": "nccl"}
    documents["inference"]["request_drain_timeout_s"] = 0.5
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "config.json").write_text("{}")
    (parent / "model.safetensors").write_bytes(b"CPU simulated checkpoint")
    for name in ("trainer", "orchestrator", "inference"):
        documents[name]["model"]["name"] = str(parent)
    documents["deployment"] = {
        "type": "single_node",
        "gpus_per_node": 4,
        "num_train_gpus": 1,
        "num_infer_gpus": 2,
        "num_rm_gpus": 1,
    }
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    documents["inference"]["server"] = {"port": port}
    documents["orchestrator"].update(num_train_workers=1)
    documents["orchestrator"]["model"]["client"]["base_url"] = [
        f"http://127.0.0.1:{port}/v1",
        f"http://127.0.0.1:{port + 1}/v1",
    ]
    documents["orchestrator"]["model"]["client"]["request_drain_replicas"] = 2
    documents["orchestrator"]["model"]["client"]["request_drain_timeout_s"] = 0.5
    judge_port = port + 2
    documents["judge"] = {
        "model": {"name": str(parent), "max_model_len": 64, "dtype": "bfloat16"},
        "server": {"port": judge_port},
        "parallel": {"tp": 1, "dp": 1},
        "api_server_count": 1,
        "data_parallel_rpc_port": 13390,
    }
    documents["orchestrator"]["train"]["env"].append(
        {
            "id": "rubric-judge-env",
            "name": "judge-arm",
            "args": {
                "custom_rm": True,
                "judge_model_path": str(parent),
                "rm_server_url": f"http://127.0.0.1:{judge_port}",
            },
        }
    )
    prepared, _, _ = prepare_documents(documents, tmp_path, pin_parent=True)
    cohort = tmp_path / "groups.json"
    cohort.write_text(
        json.dumps(
            {
                "groups": [{"env_name": "toy", "task_idx": 0}],
                "timeout_seconds": 1.0,
                "min_usable_rollouts": {"toy": 1},
                "min_distinct_tasks": {"toy": 1},
            }
        )
    )
    return prepared, cohort


def test_stationary_derivation_preserves_training_science(prepared_cohort, tmp_path):
    prepared, _ = prepared_cohort
    before = {p.name: p.read_bytes() for p in prepared.iterdir()}
    report, configs = prepare_component_run(prepared)
    derived = run_cohort.stationary_configs(prepared, report, configs, tmp_path / "screen")
    assert configs["orchestrator"].weight_broadcast.type == "nccl"
    for name, actual in derived.items():
        original_name = "inference" if name.startswith("inference-") else name
        if original_name == "inference":
            import tomllib

            from prime_rl.configs.inference import InferenceConfig

            expected = InferenceConfig.model_validate(tomllib.loads((prepared / (name + ".toml")).read_text()))
        else:
            expected = configs[original_name]
        old, new = copy.deepcopy(expected.model_dump()), actual.model_dump()
        old.pop("output_dir")
        new.pop("output_dir")
        if name != "judge":
            old.pop("weight_broadcast")
            assert new.pop("weight_broadcast")["type"] == "filesystem"
        assert old == new
    assert before == {p.name: p.read_bytes() for p in prepared.iterdir()}


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "service_exit",
        "rejected",
        "closure",
        "timeout",
        "signal",
        "drift",
        "foreign_closure",
        "missing_closure",
        "foreign_before",
        "late_signal",
        "cleanup_signal",
    ],
)
def test_owned_services_cleanup_and_failure_evidence(prepared_cohort, tmp_path, monkeypatch, fault):
    prepared, cohort = prepared_cohort
    output = tmp_path / "owned"
    before = {p.name: p.read_bytes() for p in prepared.iterdir()}
    monkeypatch.setattr(run_cohort, "observe_devices", lambda environment, plan: (True, [7, 3, 6, 2]))
    native_commands = run_cohort.commands
    script = Path(__file__).with_name("owned_cohort_shim.py")
    monkeypatch.setattr(
        run_cohort,
        "commands",
        lambda output, configs, python: {
            name: [python, str(script), str(output), name, fault] for name in native_commands(output, configs, python)
        },
    )
    if fault == "late_signal":
        original_prepare = run_cohort.prepare_component_run
        calls = []

        def late_signal(directory):
            value = original_prepare(directory)
            calls.append(directory)
            if len(calls) == 2:
                os.kill(os.getpid(), signal.SIGTERM)
            return value

        monkeypatch.setattr(run_cohort, "prepare_component_run", late_signal)
    if fault == "cleanup_signal":
        original_stop = run_cohort.LocalProcesses.stop

        def cleanup_signal(owner, name):
            original_stop(owner, name)
            if name == "screen":
                os.kill(os.getpid(), signal.SIGTERM)

        monkeypatch.setattr(run_cohort.LocalProcesses, "stop", cleanup_signal)
    report = run_cohort.run(prepared, cohort, output, 2 if fault == "timeout" else 15)
    assert report["status"] == ("passed" if fault == "none" else "failed")
    assert report["cleanup_completed"]
    assert all(row["owned_processes_stopped"] for row in report["components"].values())
    assert not report["qualified"]
    assert json.loads((output / "lifecycle.json").read_text()) == report
    assert before == {p.name: p.read_bytes() for p in prepared.iterdir()}
    if fault in {"signal", "late_signal", "cleanup_signal"}:
        assert report["signals"] == [signal.SIGTERM]
    if fault == "none":
        for name, physical in (("inference-0", "3"), ("inference-1", "6"), ("judge", "2")):
            environment = json.loads((output / (name + ".visible.json")).read_text())
            assert environment["ROCR_VISIBLE_DEVICES"] == physical
            assert environment["HIP_VISIBLE_DEVICES"] == environment["CUDA_VISIBLE_DEVICES"] == "0"
            assert ("PRIME_RL_OBSERVATION_ID" in environment) == (name != "judge")
        environment = json.loads((output / "screen/visible.json").read_text())
        assert environment["ROCR_VISIBLE_DEVICES"] == environment["HIP_VISIBLE_DEVICES"] == ""
    elif fault in {"rejected", "closure"}:
        assert report["screen"]["status"] == ("rejected" if fault == "rejected" else "passed")
        assert report["screen_status"] == report["screen"]["status"]


def test_rejects_insufficient_lifetime_before_gpu_or_process_start(prepared_cohort, tmp_path):
    prepared, cohort = prepared_cohort
    report = run_cohort.run(prepared, cohort, tmp_path / "owned", 1.5)
    assert report["status"] == "failed" and report["components"] == {}
    assert "deadline plus policy closure" in report["failure"]


def test_derivation_rejects_unverified_replica_bytes(prepared_cohort, tmp_path):
    prepared, _ = prepared_cohort
    original, configs = prepare_component_run(prepared)
    replica = prepared / "inference-0.toml"
    replica.write_text(replica.read_text() + "\n# Changed after initial verification\n")
    with pytest.raises(ValueError, match="Verified replica config changed"):
        run_cohort.stationary_configs(prepared, original, configs, tmp_path / "owned")


def test_inherited_run_controls_fail_before_launch(prepared_cohort, tmp_path, monkeypatch):
    prepared, cohort = prepared_cohort
    monkeypatch.setenv("PRIME_RL_OBSERVATION_ID", "foreign")
    report = run_cohort.run(prepared, cohort, tmp_path / "owned", 15)
    assert report["status"] == "failed" and report["components"] == {}
    assert "remove" in report["failure"]


def test_module_cli_help_and_rejected_launch(prepared_cohort, tmp_path):
    prepared, cohort = prepared_cohort
    command = [sys.executable, "-m", "prime_rl.utils.run_cohort"]
    help_result = subprocess.run([*command, "--help"], capture_output=True, text=True, timeout=30)
    assert help_result.returncode == 0 and "--cohort" in help_result.stdout
    output = tmp_path / "cli-owned"
    rejected = subprocess.run(
        [*command, str(prepared), "--cohort", str(cohort), "--output", str(output), "--timeout-seconds", "15"],
        env={**os.environ, "PRIME_RL_OBSERVATION_ID": "foreign-cli-control"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert rejected.returncode == 2
    assert json.loads(rejected.stdout) == {"status": "failed", "result": str(output / "lifecycle.json")}
    report = json.loads((output / "lifecycle.json").read_text())
    assert report["components"] == {} and "remove" in report["failure"]


def test_signal_during_integrity_checks_does_not_launch_services(prepared_cohort, tmp_path, monkeypatch):
    prepared, cohort = prepared_cohort
    original = run_cohort.prepare_component_run
    previous_handler = signal.getsignal(signal.SIGTERM)

    def interrupted(directory):
        value = original(directory)
        os.kill(os.getpid(), signal.SIGTERM)
        return value

    monkeypatch.setattr(run_cohort, "prepare_component_run", interrupted)
    monkeypatch.setattr(run_cohort, "observe_devices", lambda environment, plan: (True, [7, 3, 6, 2]))
    report = run_cohort.run(prepared, cohort, tmp_path / "owned", 15)
    assert report["status"] == "failed" and report["components"] == {}
    assert "received signal" in report["failure"]
    assert signal.getsignal(signal.SIGTERM) == previous_handler


def test_occupied_port_does_not_adopt_or_stop_unowned_listener(prepared_cohort, tmp_path, monkeypatch):
    prepared, cohort = prepared_cohort
    original, _ = prepare_component_run(prepared)
    port = original["plan"]["policies"][0]["port"]
    monkeypatch.setattr(run_cohort, "observe_devices", lambda environment, plan: (True, [7, 3, 6, 2]))
    with socket.socket() as unowned:
        unowned.bind(("127.0.0.1", port))
        unowned.listen()
        report = run_cohort.run(prepared, cohort, tmp_path / "owned", 15)
        assert report["status"] == "failed" and report["components"] == {}
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            connection, _ = unowned.accept()
            connection.close()


def test_rejects_nested_output_and_unknown_cohort(prepared_cohort, tmp_path):
    prepared, cohort = prepared_cohort
    with pytest.raises(ValueError, match="outside"):
        run_cohort.run(prepared, cohort, prepared / "screen", 15)
    data = json.loads(cohort.read_text())
    data["groups"][0]["env_name"] = "foreign"
    data["min_usable_rollouts"] = data["min_distinct_tasks"] = {"foreign": 1}
    cohort.write_text(json.dumps(data))
    report = run_cohort.run(prepared, cohort, tmp_path / "owned", 15)
    assert report["status"] == "failed" and report["components"] == {}
    assert "Unknown cohort arm" in report["failure"]


def test_bounded32k_recipe_retains_all_arms_and_explicit_budgets(tmp_path):
    import tomllib

    from prime_rl.utils.prepare_components import prepare

    recipe = Path(__file__).resolve().parents[2] / "configs/prelude/run3-services/bounded-32k"
    values = json.loads((recipe / "bindings.example.json").read_text())
    for name, value in values.items():
        if value.startswith("REPLACE_"):
            values[name] = "a" * 64 if name.endswith("SHA256") else f"/immutable/{name}"
    values["TRAINER_ZERO_HOST"] = "trainer-zero"
    bindings = tmp_path / "bindings.json"
    bindings.write_text(json.dumps(values))
    output = tmp_path / "prepared"
    prepare(
        **{name: recipe / (name + ".toml") for name in ("trainer", "orchestrator", "inference", "judge", "deployment")},
        bindings=bindings,
        output=output,
    )
    orch = tomllib.loads((output / "orchestrator.effective.toml").read_text())
    assert orch["seq_len"] == orch["train"]["sampling"]["max_completion_tokens"] == 32768
    assert orch["batch_size"] == 16 and orch["group_size"] == 4 and orch["max_steps"] == 8
    assert orch["model"]["client"]["request_timeout_s"] == 15600.0
    arms = {env["name"]: env for env in orch["train"]["env"]}
    assert set(arms) == {
        "english-math",
        "finnish-math",
        "ifeval-en",
        "ifeval-fi",
        "mtifeval-en",
        "mtifeval-fi",
        "judge-eu31-think",
        "judge-eu31-nothink",
        "judge-safety-nothink",
    }
    assert sum(env["ratio"] for env in arms.values()) == pytest.approx(1.0)
    for name in ("judge-eu31-nothink", "judge-safety-nothink"):
        assert arms[name]["sampling"]["max_completion_tokens"] == 2048
    judge = tomllib.loads((output / "judge.effective.toml").read_text())
    assert judge["model"]["max_model_len"] == 49152 and judge["parallel"] == {"tp": 2, "dp": 1}
    trainer = tomllib.loads((output / "trainer.effective.toml").read_text())
    assert trainer["model"]["optimization_dtype"] == trainer["model"]["reduce_dtype"] == "float32"
    assert trainer["optim"]["lr"] == 4e-7 and trainer["ckpt"]["interval"] == 3
    assert trainer["weight_broadcast"]["type"] == orch["weight_broadcast"]["type"] == "nccl"
