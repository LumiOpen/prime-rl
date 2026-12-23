"""Own fresh local policy/judge services for a prepared recipe's stationary cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import socket
import sys
import time
import tomllib
import traceback
import uuid
from pathlib import Path

from prime_rl.configs.inference import InferenceConfig
from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.utils.component_services import policy_services, reserved_ports, selected_devices, single_node
from prime_rl.utils.config import to_toml_dict
from prime_rl.utils.device_visibility import child_gpu_environment
from prime_rl.utils.prepare_components import _bytes
from prime_rl.utils.run_prepared import need, pin, write_report
from prime_rl.utils.run_prepared_components import (
    LocalProcesses,
    judge_ready,
    observe_devices,
    policy_ready,
    prepare_component_run,
    read_record,
)


def stationary_configs(prepared, report, configs, output):
    """Derive separate serving inputs; leave the prepared training bundle unchanged."""
    plan = report["plan"]
    need(single_node(plan), "Owned cohort currently requires a single_node component preparation")
    result = {"orchestrator": configs["orchestrator"]}
    for policy in policy_services(plan):
        name = policy["name"]
        raw = (prepared / (name + ".toml")).read_bytes()
        need(
            hashlib.sha256(raw).hexdigest() == report["prepared"]["components"][name]["submitted_config"]["sha256"],
            f"Verified replica config changed: {name}",
        )
        result[name] = InferenceConfig.model_validate(tomllib.loads(raw.decode()))
    if "judge" in configs:
        result["judge"] = configs["judge"]
    derived = {}
    for name, config in result.items():
        document = to_toml_dict(config)
        document["output_dir"] = str(output / "artifacts" / name)
        if name != "judge":
            document["weight_broadcast"] = {"type": "filesystem"}
        cls = OrchestratorConfig if name == "orchestrator" else InferenceConfig
        derived[name] = cls.model_validate(document)
    return derived


def commands(output, configs, python):
    result = {
        name: [python, "-m", "prime_rl.entrypoints.inference", "@", str(output / (name + ".toml"))]
        for name in configs
        if name != "orchestrator"
    }
    result["screen"] = [
        python,
        "-m",
        "prime_rl.utils.cohort_yield",
        "--orchestrator",
        str(output / "orchestrator.toml"),
        "--cohort",
        str(output / "cohort.json"),
        "--output",
        str(output / "screen"),
    ]
    return result


def run(prepared, cohort_path, output, timeout_seconds):
    from prime_rl.utils.cohort_yield import Cohort, validate_cohort
    from prime_rl.utils.process import DEFAULT_COMMON_ENV_VARS, DEFAULT_INFERENCE_ENV_VARS

    need(math.isfinite(timeout_seconds) and timeout_seconds > 0, "Timeout must be finite and positive")
    prepared, cohort_path, output = (Path(path).absolute() for path in (prepared, cohort_path, output))
    need(
        not output.resolve().is_relative_to(prepared.resolve()),
        "Cohort output must be outside the training preparation",
    )
    output.mkdir(parents=True, exist_ok=False)
    owned = LocalProcesses(output)
    report = {
        "schema_version": 1,
        "kind": "prime_rl_owned_cohort",
        "status": "failed",
        "qualified": False,
        "cleanup_completed": False,
        "scope": "Owned stationary rollout yield only; no optimizer, transfers, numerical or learning qualification.",
        "observation_id": str(uuid.uuid4()),
        "observation_directory": str(output / "observations"),
        "services": {},
    }
    stopped = []
    handlers = {}
    completed = False
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.signal(signum, lambda number, frame: stopped.append(number))
        original, configs = prepare_component_run(prepared)
        need(single_node(original["plan"]), "Owned cohort currently requires a single_node component preparation")
        report["preparation"] = {
            key: original[key] for key in ("prepared", "source", "runtime", "parent", "judge_parent", "plan")
        }
        report["cohort_input"] = pin(cohort_path)
        cohort = Cohort.model_validate(read_record(cohort_path))
        derived = stationary_configs(prepared, original, configs, output)
        validate_cohort(derived["orchestrator"], cohort)
        need(
            timeout_seconds > cohort.timeout_seconds + derived["orchestrator"].model.client.request_drain_timeout_s,
            "Owned timeout must exceed the cohort deadline plus policy closure; also allow service startup time",
        )
        rocm, assigned = observe_devices(os.environ, original["plan"])
        selected = selected_devices(original["plan"], 0, assigned)
        report["assigned_devices"] = assigned
        report["stationary_derivation"] = {
            "training_transport": configs["orchestrator"].weight_broadcast.type,
            "cohort_transport": "filesystem",
            "output_directories": str(output / "artifacts"),
            "trainer_started": False,
            "weight_updates": False,
        }
        (output / "cohort.json").write_bytes(cohort_path.read_bytes())
        need(pin(cohort_path) == report["cohort_input"], "Cohort changed while preparing")
        for name, config in derived.items():
            (output / (name + ".toml")).write_bytes(_bytes(to_toml_dict(config)))
        paths = [output / "cohort.json", *(output / (name + ".toml") for name in derived)]
        report["derived_files"] = {path.name: pin(path) for path in paths}
        plan = {key: value for key, value in original["plan"].items() if key != "nccl"}
        report["plan"] = plan
        for port in reserved_ports(plan, configs).values():
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", port))
        launch = commands(output, derived, sys.executable)
        observation = {
            "PRIME_RL_OBSERVATION_ID": report["observation_id"],
            "PRIME_RL_OBSERVATION_DIR": report["observation_directory"],
            "PRIME_RL_OBSERVATION_REQUIRED": "1",
        }

        def start(name):
            component = "orchestrator" if name == "screen" else name
            environment = {
                **os.environ,
                **DEFAULT_COMMON_ENV_VARS,
                **(DEFAULT_INFERENCE_ENV_VARS if name != "screen" else {}),
                **derived[component].env_vars,
                **child_gpu_environment(selected[component], rocm=rocm),
                "NO_PROXY": "*",
                "no_proxy": "*",
                **(observation if name != "judge" else {}),
            }
            owned.start(name, launch[name], environment)

        deadline = time.monotonic() + timeout_seconds

        def tick():
            need(not stopped, f"Owned cohort received signal {stopped}")
            if time.monotonic() >= deadline:
                raise TimeoutError("Owned cohort service lifetime expired")
            owned.check()

        for name in derived:
            if name != "orchestrator":
                tick()
                start(name)
        pending = {name for name in derived if name != "orchestrator"}
        while pending:
            tick()
            for name in tuple(pending):
                owner = owned.children[name]["owner"]
                if name == "judge":
                    ready = judge_ready(plan["judge"], owner)
                else:
                    policy = next(row for row in policy_services(plan) if row["name"] == name)
                    ready = policy_ready(policy["endpoint"], report, owner)
                if ready:
                    report["services"][name] = {"readiness": ready, "physical_devices": selected[name]}
                    pending.remove(name)
            if pending:
                time.sleep(0.1)
        tick()
        start("screen")
        while not owned.finished("screen"):
            tick()
            time.sleep(0.1)
        tick()
        report["screen"] = read_record(output / "screen/result.json")
        need(
            report["screen"]["status"] == "passed" and report["screen"]["cleanup_completed"] is True,
            "Native cohort did not pass and clean up",
        )
        engines = sorted(
            service["readiness"]["engine_id"] for name, service in report["services"].items() if name != "judge"
        )
        need(
            sorted(row["engine_id"] for row in report["screen"]["policy_before"]) == engines
            and sorted(row["engine_id"] for row in report["screen"]["policy_closure_acknowledgements"]) == engines,
            "Screen closure does not cover exactly the owned policy engines",
        )
        completed = True
    except BaseException:
        report["failure"] = traceback.format_exc()
    finally:
        for name in reversed(owned.children):
            owned.stop(name)
        report["components"] = owned.receipt()
        report["cleanup_completed"] = all(
            item["owned_processes_stopped"] and item["cleanup_error"] is None for item in report["components"].values()
        )
        if completed and report["cleanup_completed"] and not stopped:
            try:
                need({path.name: pin(path) for path in paths} == report["derived_files"], "Stationary inputs changed")
                need(pin(cohort_path) == report["cohort_input"], "Authored cohort changed during execution")
                current, _ = prepare_component_run(prepared)
                need(
                    all(current[key] == value for key, value in report["preparation"].items()),
                    "Prepared inputs, native source, runtime or parent changed during cohort",
                )
                need(not stopped, f"Owned cohort received signal {stopped}")
                report["status"] = "passed"
            except BaseException:
                report["failure"] = traceback.format_exc()
        result = output / "screen/result.json"
        if result.exists() and "screen" not in report:
            try:
                report["screen"] = read_record(result)
            except (OSError, ValueError) as error:
                report["screen_receipt_failure"] = str(error)
        screen = report.get("screen")
        report["screen_status"] = screen.get("status") if isinstance(screen, dict) else None
        report["signals"] = list(stopped)
        if stopped:
            report["status"] = "failed"
            report.setdefault("failure", f"Owned cohort received signal {stopped}")
        try:
            write_report(output / "lifecycle.json", report)
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, required=True)
    args = parser.parse_args()
    report = run(args.prepared, args.cohort, args.output, args.timeout_seconds)
    print(json.dumps({"status": report["status"], "result": str(args.output / "lifecycle.json")}))
    raise SystemExit(0 if report["status"] == "passed" else 2)


if __name__ == "__main__":
    main()
