"""Prepare and supervise an observed single-run stock async checkpoint resume."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import sys
import time
import tomllib
import traceback
import urllib.error
import urllib.request
from pathlib import Path

from prime_rl.utils import async_checkpoint_lifecycle as lifecycle
from prime_rl.utils import checkpoint_observation as observation
from prime_rl.utils.async_checkpoint_owned import OwnedProcesses

SCHEMA = "prime-rl-stock-async-resume-v1"
ROLES = ("policy-0", "policy-1", "trainer", "orchestrator")
NATIVE = Path(__file__).resolve().parents[3]
RESUME_STEP = 2
FINAL_STEP = 4
WORLD_SIZE = 4
need, pin, read_json, write_new = observation.need, observation.pin, observation.read_json, observation.write_new


def readonly(path):
    return not Path(path).stat().st_mode & 0o222 or bool(os.statvfs(path).f_flag & os.ST_RDONLY)


def checked_tree(root, expected, *, read_only=False):
    root = Path(root)
    need(root.is_dir() and not root.is_symlink(), f"Missing regular input tree: {root}")
    entries = list(root.rglob("*"))
    need(all(not path.is_symlink() for path in entries), f"Linked input in {root}")
    need(
        not read_only or all(readonly(path) for path in [root, *entries] if path.is_dir()),
        f"Source directories must be read-only: {root}",
    )
    files = {str(path.relative_to(root)): path for path in entries if path.is_file()}
    need(set(files) == set(expected), f"Input tree membership differs: {root}")
    for name, path in files.items():
        need(pin(path) == expected[name], f"Input bytes differ: {path}")
        need(not read_only or readonly(path), f"Source checkpoint must be read-only: {path}")
    return {name: expected[name] for name in sorted(expected)}


def verify_native(request):
    expected_root = Path(request["namespace"]) / "source/native"
    need(NATIVE == expected_root.resolve(), "Operator must run from the fresh declared native source")
    inventory_path = Path(request["source_inventory"]["path"])
    need(pin(inventory_path) == request["source_inventory"]["pin"], "Native inventory pin differs")
    inventory = read_json(inventory_path)
    found = {str(path.relative_to(NATIVE.parent)) for path in NATIVE.rglob("*") if path.is_file() or path.is_symlink()}
    need(found == set(inventory), "Native source membership differs")
    for name, expected in inventory.items():
        path = NATIVE.parent / name
        need(path.resolve().is_relative_to(NATIVE), "Native source link escapes the declared source")
        if "symlink" in expected:
            need(path.is_symlink() and os.readlink(path) == expected["symlink"], "Native source link differs")
        else:
            need(
                not path.is_symlink() and pin(path) == {key: expected[key] for key in ("bytes", "sha256")},
                f"Native source bytes differ: {name}",
            )
            need(readonly(path), f"Native source copy must be read-only: {name}")
            need(bool(path.stat().st_mode & 0o111) == expected["executable"], "Native executable mode differs")
    for name, module in sys.modules.items():
        if name == "prime_rl" or name.startswith("prime_rl."):
            origin = getattr(module, "__file__", None)
            need(origin is None or Path(origin).resolve().is_relative_to(NATIVE), f"Wrong native import: {name}")
    return request["source_inventory"]


def verify_runtime(request):
    runtime = request["runtime"]
    need(
        type(runtime["pythonpath"]) is list and len(runtime["pythonpath"]) == len(set(runtime["pythonpath"])),
        "Declare distinct runtime Python search paths",
    )
    need(
        all(
            type(path) is str and Path(path).is_absolute() and Path(path).is_dir() and readonly(path)
            for path in runtime["pythonpath"]
        ),
        "Runtime Python search paths must be existing read-only directories",
    )
    need(
        set(runtime["packages"]) == {"torch", "vllm", "transformers", "triton", "flash-attn"}
        and all(type(value) is str and value for value in runtime["packages"].values()),
        "Pin every training/inference runtime package version",
    )
    need(Path(sys.executable).resolve() == Path(runtime["python"]).resolve(), "Wrong resume preparation/runtime Python")
    for name, expected in runtime["files"].items():
        need(pin(name) == expected, f"Runtime input changed: {name}")
    actual = {name: lifecycle.package_version(name) for name in runtime["packages"]}
    need(actual == runtime["packages"], "Runtime package versions differ")
    return actual


def verify_assets(request):
    need(request["parent_model"] in request["assets"], "Released parent assets must be pinned")
    for root, expected in request["assets"].items():
        checked_tree(root, expected, read_only=True)


def checkpoint_paths(namespace):
    trainer = Path(namespace) / "output/trainer"
    return trainer, trainer / f"checkpoints/step_{RESUME_STEP}/trainer", trainer / "run_default"


def verify_original(request):
    source = request["original_checkpoint"]
    trainer = checked_tree(source["trainer"], source["trainer_files"], read_only=True)
    progress = Path(source["orchestrator"])
    need(readonly(progress), "Original orchestrator checkpoint must be read-only")
    need(readonly(progress.parent), "Original Progress directory must be read-only")
    need(pin(progress) == source["orchestrator_pin"], "Original orchestrator checkpoint changed")
    return {"trainer": trainer, "orchestrator": source["orchestrator_pin"]}


def verify_seed(request, *, pristine):
    trainer_output, copied, orchestrator_output = checkpoint_paths(request["namespace"])
    source = request["original_checkpoint"]
    checked_tree(copied, source["trainer_files"], read_only=True)
    original = Path(source["trainer"])
    for name in source["trainer_files"]:
        target = copied / name
        need(target.stat().st_nlink == 1 and not os.path.samefile(target, original / name), "Checkpoint copy is linked")
    progress = orchestrator_output / f"checkpoints/step_{RESUME_STEP}/orchestrator/progress.pt"
    need(readonly(progress) and progress.stat().st_nlink == 1, "Copied Progress must be read-only without hardlinks")
    need(readonly(progress.parent), "Copied Progress directory must be read-only")
    need(not os.path.samefile(progress, source["orchestrator"]), "Progress copy aliases original")
    need(pin(progress) == source["orchestrator_pin"], "Copied Progress bytes differ")
    if pristine:
        allowed = {str(path.relative_to(trainer_output)) for path in copied.rglob("*") if path.is_file()}
        allowed.add(str(progress.relative_to(trainer_output)))
        entries = list(trainer_output.rglob("*"))
        need(all(not path.is_symlink() for path in entries), "Linked initial output")
        need(
            {str(path.relative_to(trainer_output)) for path in entries if path.is_file()} == allowed,
            "Fresh resume output contains old transports, control buffers or other files",
        )
        allowed_directories = {
            str(parent.relative_to(trainer_output))
            for name in allowed
            for parent in (trainer_output / name).parents
            if parent.is_relative_to(trainer_output)
        }
        need(
            all(str(path.relative_to(trainer_output)) in allowed_directories for path in entries if path.is_dir()),
            "Fresh resume output contains an old empty buffer directory",
        )
    return copied, progress


def pinned_configs(request):
    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.configs.trainer import TrainerConfig

    classes = {
        "trainer": TrainerConfig,
        "orchestrator": OrchestratorConfig,
        "policy-0": InferenceConfig,
        "policy-1": InferenceConfig,
    }
    need(set(request["baseline_configs"]) == set(ROLES), "Four baseline role configs are required")
    configs = {}
    for role, source in request["baseline_configs"].items():
        need(pin(source["path"]) == source["pin"], f"Baseline config changed: {role}")
        configs[role] = classes[role].model_validate(tomllib.loads(Path(source["path"]).read_text()))
    return configs


def reject_prior_output_paths(value, roots, location="config"):
    if isinstance(value, dict):
        for key, child in value.items():
            reject_prior_output_paths(child, roots, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            reject_prior_output_paths(child, roots, f"{location}[{index}]")
    elif isinstance(value, str):
        for root in roots:
            pattern = re.escape(str(root).rstrip("/")) + r"""(?=$|[/\s'":;])"""
            need(not re.search(pattern, value), f"Derived config retains prior output path at {location}")


def read_validated_config(path, expected):
    parsed = type(expected).model_validate(tomllib.loads(Path(path).read_text()))
    need(
        parsed.model_dump(mode="json") == expected.model_dump(mode="json"),
        f"Serialized role config differs from validated configuration: {path}",
    )
    return parsed


def write_config(path, config):
    import tomli_w

    from prime_rl.utils.config import to_toml_dict

    with Path(path).open("x") as stream:
        stream.write(tomli_w.dumps(to_toml_dict(config)))
    read_validated_config(path, config)
    return {"pin": pin(path), "roundtrip_equal": True}


def derive_configs(request):
    configs = pinned_configs(request)
    trainer, orchestrator = configs["trainer"], configs["orchestrator"]
    need(trainer.max_steps == orchestrator.max_steps == FINAL_STEP, "Retain the original four-update horizon")
    need(
        trainer.ckpt
        and orchestrator.ckpt
        and trainer.ckpt.resume_step is None
        and orchestrator.ckpt.resume_step is None,
        "Baseline config must describe the original non-resumed run",
    )
    need(trainer.ckpt.interval == orchestrator.ckpt.interval == RESUME_STEP, "Retain the selected interval checkpoint")
    need(
        trainer.model.seq_len == orchestrator.seq_len == orchestrator.train.sampling.max_completion_tokens == 32768,
        "Retain authored 32K sequence and completion limits",
    )
    need(
        orchestrator.batch_size == 32 and orchestrator.group_size == 8 and orchestrator.max_off_policy_steps == 8,
        "Retain original batch/group/off-policy settings",
    )
    need(
        trainer.model.impl == "hf"
        and trainer.model.attn == "flash_attention_2"
        and trainer.model.optimization_dtype == trainer.model.reduce_dtype == "float32",
        "Original arithmetic differs",
    )
    need(
        not trainer.model.optim_cpu_offload and not trainer.model.fsdp_cpu_offload,
        "Observed resume forbids CPU offload",
    )
    need(trainer.weight_broadcast.type == orchestrator.weight_broadcast.type == "nccl", "Keep native NCCL transfer")
    need(
        trainer.weight_broadcast.inference_world_size == orchestrator.weight_broadcast.inference_world_size == 2,
        "Expected two policy replicas",
    )
    need(
        trainer.scheduler.type == "constant" and trainer.optim.type == "adamw",
        "Keep the original AdamW/constant schedule",
    )
    need(trainer.model.name == orchestrator.model.name == request["parent_model"], "Released SFT parent differs")
    need(
        all(environment.args.get("dataset_name") in request["assets"] for environment in orchestrator.train.env),
        "Every native dataset snapshot must be pinned",
    )
    for role in ("policy-0", "policy-1"):
        policy = configs[role]
        need(
            policy.model.name == request["parent_model"] and policy.model.max_model_len == 32768,
            "Original policy parent/context differs",
        )
        need(
            policy.model.dtype == "bfloat16" and policy.parallel.tp == policy.parallel.dp == 1,
            "Expected BF16 TP1 policy",
        )
        need(
            not any(key.endswith("VISIBLE_DEVICES") or key == "GPU_DEVICE_ORDINAL" for key in policy.env_vars),
            "Policy config must not override explicit execution placement",
        )
    trainer_output, _, orchestrator_output = checkpoint_paths(request["namespace"])
    derived = {}
    for role, config in configs.items():
        raw = config.model_dump(mode="json")
        if role in ("trainer", "orchestrator"):
            raw["output_dir"] = str(trainer_output if role == "trainer" else orchestrator_output)
            raw["ckpt"]["resume_step"] = RESUME_STEP
            raw["ckpt"]["keep_last"] = None
            raw["ckpt"]["keep_interval"] = None
            need(not raw["ckpt"].get("skip_progress", False), "Progress restoration cannot be skipped")
            if role == "trainer":
                need(
                    not raw["ckpt"].get("skip_optimizer", False) and not raw["ckpt"].get("skip_scheduler", False),
                    "Optimizer/scheduler restoration cannot be skipped",
                )
                need(raw["ckpt"].get("output_dir") is None, "Separate checkpoint write/read override unsupported")
            else:
                raw["log"]["level"] = "debug"
        derived[role] = type(config).model_validate(raw)
    prior_roots = [trainer.output_dir, orchestrator.output_dir]
    for role in ("trainer", "orchestrator"):
        reject_prior_output_paths(derived[role].model_dump(mode="json"), prior_roots, role)
    return configs, derived


def validate_request(request):
    need(request["schema"] == SCHEMA and request["source_label"] == "instrumented-stock-499", "Wrong resume contract")
    need(
        request["observer_revision"] and request["source_revision"] and request["launch_id"],
        "Explicit source/launch identities required",
    )
    namespace = Path(request["namespace"])
    need(namespace.is_absolute() and namespace.is_dir(), "Root must stage a fresh absolute namespace")
    need(set(request["role_environment"]) == set(ROLES), "Explicit environment placement is required for every role")
    for role, environment in request["role_environment"].items():
        need(
            all(type(key) is str and type(value) is str for key, value in environment.items()),
            "Environment must contain strings",
        )
        need(
            not any(
                key.startswith(
                    ("PRIME_RL_NATIVE_BF16_", "PRIME_RL_PARITY_", "PRIME_RL_EXACT_", "PRIME_RL_CHECKPOINT_OBSERVATION_")
                )
                for key in environment
            ),
            "Request cannot inject other arithmetic/observation controls",
        )
        if role == "orchestrator":
            need(
                all(
                    environment.get(key) == "-1"
                    for key in (
                        "ROCR_VISIBLE_DEVICES",
                        "HIP_VISIBLE_DEVICES",
                        "CUDA_VISIBLE_DEVICES",
                        "GPU_DEVICE_ORDINAL",
                    )
                ),
                "Orchestrator must have explicit CPU-only visibility",
            )
    need(0 < request["timeout_seconds"] <= 14400, "Resume supervisor timeout must be 1–14400 seconds")
    need(0 < request["observation_timeout_seconds"] <= 1800, "Observation gate timeout must be 1–1800 seconds")
    return namespace


def prepare(request_path):
    request = read_json(request_path)
    namespace = validate_request(request)
    prepared, runtime = namespace / "prepared", namespace / "runtime"
    need(not prepared.exists() and not runtime.exists(), "Prepared/runtime receipt namespaces must be fresh")
    verify_native(request)
    verify_runtime(request)
    verify_assets(request)
    original = verify_original(request)
    copied, progress = verify_seed(request, pristine=True)
    baseline, configs = derive_configs(request)
    prepared.mkdir()
    runtime.mkdir()
    write_new(prepared / "request.json", request)
    serialized = {role: write_config(prepared / f"{role}.toml", config) for role, config in configs.items()}
    write_new(
        prepared / "config-derivation.json",
        {
            "before": {role: config.model_dump(mode="json") for role, config in baseline.items()},
            "after": {role: config.model_dump(mode="json") for role, config in configs.items()},
            "serialized": serialized,
            "scope": "Fresh outputs, resume step, disabled copy retention cleanup and observation logging; scientific settings retained.",
        },
    )
    trainer_output, _, orchestrator_output = checkpoint_paths(namespace)
    observation.build_plan(
        copied,
        progress,
        prepared / "load-plan.json",
        prepared / "load-receipts",
        request["launch_id"],
        WORLD_SIZE,
        RESUME_STEP,
        request["observation_timeout_seconds"],
        trainer_output,
        orchestrator_output,
    )
    write_new(
        runtime / "identity.json",
        {
            "python": sys.executable,
            "python_file": pin(Path(sys.executable).resolve()),
            "files": request["runtime"]["files"],
            "packages": verify_runtime(request),
            "source_revision": request["source_revision"],
        },
    )
    need(verify_original(request) == original, "Original checkpoint changed during preparation")
    verify_seed(request, pristine=True)
    plan = {
        "schema": SCHEMA,
        "qualification": False,
        "launch_id": request["launch_id"],
        "original": original,
        "source": verify_native(request),
        "files": {p.name: pin(p) for p in prepared.iterdir() if p.is_file()},
        "runtime_receipt": pin(runtime / "identity.json"),
        "expected_updates": [3, 4],
        "expected_reload_versions": [2],
        "scope": "Instrumented stock resume observations; no numerical, RNG, source-cursor or trajectory qualification.",
    }
    write_new(prepared / "plan.json", plan)
    return plan


def unchanged(prepared, *, pristine):
    prepared = Path(prepared)
    plan, request = read_json(prepared / "plan.json"), read_json(prepared / "request.json")
    need(prepared.resolve() == (Path(request["namespace"]) / "prepared").resolve(), "Wrong prepared namespace")
    for name, expected in plan["files"].items():
        need(pin(prepared / name) == expected, f"Prepared input changed: {name}")
    need(
        pin(Path(request["namespace"]) / "runtime/identity.json") == plan["runtime_receipt"], "Runtime receipt changed"
    )
    runtime_identity = read_json(Path(request["namespace"]) / "runtime/identity.json")
    need(pin(Path(sys.executable).resolve()) == runtime_identity["python_file"], "Runtime Python binary changed")
    verify_native(request)
    verify_runtime(request)
    verify_assets(request)
    pinned_configs(request)
    need(verify_original(request) == plan["original"], "Original checkpoint changed")
    verify_seed(request, pristine=pristine)
    if pristine:
        require_empty_load_receipts(prepared)
    return request, plan


def require_empty_load_receipts(prepared):
    receipts = Path(prepared) / "load-receipts"
    need(
        receipts.is_dir() and not receipts.is_symlink() and not any(receipts.iterdir()),
        "A fresh empty loaded-state receipt directory is required before launch",
    )


def accept_loaded_receipts(prepared, processes):
    plan_path = Path(prepared) / "load-plan.json"
    plan = read_json(plan_path)
    plan["plan_sha256"] = pin(plan_path)["sha256"]
    need(
        pin(plan_path) == read_json(Path(prepared) / "plan.json")["files"]["load-plan.json"],
        "Prepared load plan changed",
    )
    results = observation.verify_receipts(plan)
    need(results is not None and len(results) == WORLD_SIZE + 1, "Five matching loaded-state receipts are required")
    role_processes = {row["role"]: row for row in processes}
    need(set(role_processes) == set(ROLES) and len(processes) == len(ROLES), "Missing or duplicate supervised role")
    trainer_pids = []
    for role, receipt in results.items():
        owner = role_processes["orchestrator" if role == "orchestrator" else "trainer"]
        pid = receipt.get("pid")
        need(
            type(pid) is int and str(pid) in owner["owned_processes"], f"Load receipt is not from an owned role: {role}"
        )
        if role == "orchestrator":
            need(receipt["observed"] == plan["orchestrator_progress"], "Orchestrator loaded Progress receipt differs")
            continue
        trainer_pids.append(pid)
        actual = receipt["observed"]
        need(set(actual) == set(plan["trainer_state"]), f"Missing loaded state in receipt: {role}")
        for name, expected in plan["trainer_state"].items():
            if expected["kind"] == "scalar":
                need(actual[name] == expected["value"], f"Loaded scalar receipt differs: {role}: {name}")
            else:
                tensor = actual[name]
                need(
                    tensor["shape"] == expected["shape"] and tensor["dtype"] == expected["dtype"],
                    "Receipt tensor shape/dtype differs",
                )
                chunk = {key: tensor[key] for key in ("offsets", "sizes", "sha256")}
                need(chunk in expected["chunks"], f"Loaded tensor receipt differs: {role}: {name}")
    need(len(set(trainer_pids)) == WORLD_SIZE, "Trainer load receipts do not belong to four distinct workers")
    return {
        "plan": pin(plan_path),
        "files": {role: pin(Path(plan["receipts"]) / f"{role}.json") for role in results},
        "scope": "Five matched post-load receipts with supervised PID membership; actual start identities retained by supervisor.",
    }


def completed_updates_and_reloads(trainer_log, orchestrator_log, policy_logs=None, orchestrator_output=None):
    steps = lifecycle.optimizer_steps(trainer_log)
    need(steps == [3, 4], "Resumed trainer must complete exactly updates 3 and 4")
    need("RL trainer finished!" in trainer_log, "Missing native terminal trainer marker")
    need(
        not lifecycle.reload_events(orchestrator_log),
        "Require exactly the startup policy-v2 reload, without watcher reloads",
    )
    plain_trainer = re.sub(r"\x1b\[[0-9;]*m", "", trainer_log)
    plain_orchestrator = re.sub(r"\x1b\[[0-9;]*m", "", orchestrator_log)
    starts = [
        (number, line)
        for number, line in enumerate(plain_trainer.splitlines(), 1)
        if "Broadcasting startup policy weights (v" in line
    ]
    need(
        len(starts) == WORLD_SIZE and all("(v2)" in line for _, line in starts),
        "Require four native startup-v2 broadcasts",
    )
    need(not re.search(r"Updating weights to step \d+", plain_orchestrator), "Unexpected watcher reload attempt")
    markers = {
        "resume": "Resuming orchestrator from checkpoint step 2",
        "update": "Updating policy in-flight to v2",
        "paused": "All inference engines paused",
        "ready": f"Created NCCL_READY marker at {orchestrator_output}/broadcasts/step_2/NCCL_READY",
        "resumed": "All inference engines resumed",
        "loop": "Starting orchestrator loop (max_steps=4)",
    }
    evidence = {}
    lines = plain_orchestrator.splitlines()
    need(
        re.findall(r"Updating policy in-flight to v(\d+)", plain_orchestrator) == ["2"],
        "Require exactly the startup policy-v2 reload",
    )
    for name, marker in markers.items():
        found = [(number, line) for number, line in enumerate(lines, 1) if marker in line]
        need(len(found) == 1, f"Missing or repeated native startup marker: {name}")
        evidence[name] = {"log_line": found[0][0], "native_log": found[0][1]}
    positions = [row["log_line"] for row in evidence.values()]
    need(
        positions == sorted(positions) and len(set(positions)) == len(positions),
        "Native startup markers are out of order",
    )
    need(
        policy_logs is not None and set(policy_logs) == {"policy-0", "policy-1"}, "Both native policy logs are required"
    )
    policy_evidence = {}
    for role, log in policy_logs.items():
        posts = [
            (number, line, re.search(r'"POST /update_weights HTTP/1\.[01]" (\d{3})', line))
            for number, line in enumerate(log.splitlines(), 1)
        ]
        posts = [(number, line, match.group(1)) for number, line, match in posts if match]
        need(
            len(posts) == 1 and posts[0][2] == "200",
            f"Missing unique successful startup weight-update response: {role}",
        )
        policy_evidence[role] = {"log_line": posts[0][0], "native_log": posts[0][1], "http_status": 200}
    return steps, [
        {
            "version": 2,
            "mode": "joined_native_startup_transfer",
            "trainer_start_lines": [{"log_line": number, "native_log": line} for number, line in starts],
            "orchestrator": evidence,
            "policy_http": policy_evidence,
            "scope": "Native startup ordering and both successful update RPCs; no per-token or inference tensor identity claim.",
        }
    ]


def collect_completion(configs, output, prepared, processes):
    trainer = configs["trainer"]["config"].output_dir
    logs = {role: (Path(output) / f"{role}.log").read_text(errors="replace") for role in ROLES}
    steps, reloads = completed_updates_and_reloads(
        logs["trainer"],
        logs["orchestrator"],
        {role: logs[role] for role in ("policy-0", "policy-1")},
        configs["orchestrator"]["config"].output_dir,
    )
    loaded = accept_loaded_receipts(prepared, processes)
    exports = {}
    for step in steps:
        paths = list(trainer.glob(f"**/token_exports/step_{step}"))
        need(len(paths) == 1 and (paths[0] / "STABLE").is_file(), f"Missing unique stable token export for step {step}")
        files = sorted(paths[0].glob("rank_*.jsonl"))
        need(
            {path.name for path in files} == {f"rank_{rank}.jsonl" for rank in range(WORLD_SIZE)},
            "Missing trainer-rank token exports",
        )
        need(all(path.stat().st_size for path in files), "Empty native resumed token export")
        exports[str(step)] = {str(path): pin(path) for path in files}
    checkpoint, weights = trainer / "checkpoints/step_4", trainer / "weights/step_4"
    dcp = lifecycle.validate_dcp_checkpoint(checkpoint / "trainer")
    need(
        (weights / "STABLE").is_file() and (weights / "config.json").is_file() and list(weights.glob("*.safetensors")),
        "Missing stable final HF export",
    )
    trace_files = sorted((trainer / "run_default/rollouts").glob("step_*/train/*/traces.jsonl"))
    need(trace_files, "Missing native resumed rollout traces")
    return {
        "optimizer_steps": steps,
        "reloads": reloads,
        "loaded_state": loaded,
        "token_exports": exports,
        "optimizer_checkpoint": {
            "path": str(checkpoint),
            "files": lifecycle.tree_pin(checkpoint),
            "completion_evidence": dcp,
        },
        "hf_weight_export": {"path": str(weights), "files": lifecycle.tree_pin(weights)},
        "rollout_traces": {str(path): pin(path) for path in trace_files},
        "qualification": False,
        "reload_scope": "Stock horizon skips later broadcasts; startup v2 only. No per-token weight or exact trajectory claim.",
    }


def role_environments(request, prepared):
    inherited = dict(os.environ)
    need(
        not any(
            key.startswith(
                ("PRIME_RL_NATIVE_BF16_", "PRIME_RL_PARITY_", "PRIME_RL_EXACT_", "PRIME_RL_CHECKPOINT_OBSERVATION_")
            )
            for key in inherited
        ),
        "Remove inherited diagnostic controls",
    )
    paths = [
        str(NATIVE / name)
        for name in (
            "src",
            "packages/prime-rl-configs/src",
            "deps/pydantic-config/src",
            "deps/renderers",
            "deps/verifiers",
        )
    ]
    paths.extend(str(path) for path in sorted((NATIVE / "envs").iterdir()) if path.is_dir())
    paths.extend(request["runtime"]["pythonpath"])
    pythonpath = os.pathsep.join(paths)
    environments = {}
    for role in ROLES:
        environment = {
            **inherited,
            **request["role_environment"][role],
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": pythonpath,
        }
        environment[observation.PLAN_ENV] = str(Path(prepared) / "load-plan.json")
        environment[observation.PIN_ENV] = pin(Path(prepared) / "load-plan.json")["sha256"]
        environments[role] = environment
    return environments


def run(prepared):
    prepared = Path(prepared).resolve()
    request, plan = unchanged(prepared, pristine=True)
    namespace = validate_request(request)
    output = namespace / "output/operator"
    need(not output.exists(), "Fresh resume supervisor output is required")
    _, derived = derive_configs(request)
    configs = {
        role: {
            "config": read_validated_config(prepared / f"{role}.toml", config),
            "path": prepared / f"{role}.toml",
            "derived_pin": pin(prepared / f"{role}.toml"),
        }
        for role, config in derived.items()
    }
    environments = role_environments(request, prepared)
    ports = [configs[role]["config"].server.port for role in ("policy-0", "policy-1")]
    ports += [configs[role]["config"].data_parallel_rpc_port for role in ("policy-0", "policy-1")]
    ports += [configs["trainer"]["config"].weight_broadcast.port]
    need(len(set(ports)) == len(ports), "Role ports collide")
    for port in ports:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
    output.mkdir()
    receipts, entries = [], []
    report = {
        "schema": SCHEMA,
        "status": "running",
        "qualification": False,
        "cleanup_completed": False,
        "source_label": "instrumented-stock-499",
        "source_revision": request["source_revision"],
        "observer_revision": request["observer_revision"],
        "launch_id": request["launch_id"],
        "processes": receipts,
        "prepared_plan": pin(prepared / "plan.json"),
        "runtime_packages": verify_runtime(request),
    }
    lifecycle.write(output / "result.json", report)
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    previous = {sig: signal.getsignal(sig) for sig in signals}

    def interrupted(sig, frame):
        raise lifecycle.Interrupted(f"Resume operator signal/deadline: {sig}")

    for sig in signals:
        signal.signal(sig, interrupted)
    signal.setitimer(signal.ITIMER_REAL, request["timeout_seconds"])
    try:
        for role in ("policy-0", "policy-1"):
            lifecycle.start_owned(
                role,
                lifecycle.launch_args("-m", "prime_rl.entrypoints.inference", "@", str(configs[role]["path"])),
                environments[role],
                NATIVE,
                output,
                receipts,
                entries,
                OwnedProcesses,
            )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        ready, deadline = set(), time.monotonic() + 900
        while len(ready) != 2:
            lifecycle.check_entries(entries, set(), output, lifecycle.stop)
            need(time.monotonic() < deadline, "Policy startup exceeded 900 seconds")
            for process, receipt, owner in entries:
                role = receipt["role"]
                port = configs[role]["config"].server.port
                if role in ready or not lifecycle.owns_listener(owner, port):
                    continue
                try:
                    with opener.open(f"http://127.0.0.1:{port}/health", timeout=2):
                        pass
                    with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
                        models = json.load(response)
                except (urllib.error.URLError, TimeoutError):
                    continue
                need(
                    request["parent_model"] in {row["id"] for row in models["data"]},
                    "Owned policy advertises wrong parent",
                )
                receipt["ready_unix"] = time.time()
                ready.add(role)
            time.sleep(0.2)
        for role in ("trainer", "orchestrator"):
            arguments = (
                (
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc_per_node",
                    str(WORLD_SIZE),
                    "--module",
                    "prime_rl.entrypoints.trainer",
                )
                if role == "trainer"
                else ("-m", "prime_rl.entrypoints.orchestrator")
            )
            lifecycle.start_owned(
                role,
                lifecycle.launch_args(*arguments, "@", str(configs[role]["path"])),
                environments[role],
                NATIVE,
                output,
                receipts,
                entries,
                OwnedProcesses,
            )
        while lifecycle.check_entries(entries, {"trainer", "orchestrator"}, output, lifecycle.stop) != {
            "trainer",
            "orchestrator",
        }:
            lifecycle.verify_derived_configs(lifecycle, configs)
            lifecycle.write(output / "result.json", report)
            time.sleep(1)
        # Capture the retained ownership identities before checking native worker receipts.
        for _, receipt, owner in entries:
            owner.refresh()
            receipt["owned_processes"] = {str(pid): ticks for pid, ticks in owner.known.items()}
        report["completion"] = collect_completion(configs, output, prepared, receipts)
        lifecycle.verify_derived_configs(lifecycle, configs)
        unchanged(prepared, pristine=False)
        report["status"] = "completed"
    except BaseException:
        report["status"] = "failed"
        report["failure"] = traceback.format_exc()
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for sig in signals:
            signal.signal(sig, signal.SIG_IGN)
        errors = []
        for process, receipt, owner in reversed(entries):
            try:
                lifecycle.stop(process, receipt, owner)
            except BaseException as error:
                errors.append(f"{receipt['role']}: {type(error).__name__}: {error}")
        try:
            report["original_checkpoint_after"] = verify_original(request)
            verify_seed(request, pristine=False)
        except BaseException as error:
            errors.append(f"Immutable checkpoint verification: {type(error).__name__}: {error}")
        report["cleanup_completed"] = not errors and all(row["owned_processes_stopped"] for row in receipts)
        if report["status"] == "completed":
            try:
                report["accepted_exit_receipts"] = lifecycle.completed_exit_receipts(report)
            except BaseException as error:
                errors.append(f"Terminal role exit verification: {type(error).__name__}: {error}")
        if errors or not report["cleanup_completed"]:
            report["status"] = "failed"
            report["cleanup_errors"] = errors
        report["ended_unix"] = time.time()
        lifecycle.write(output / "result.json", report)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if errors:
            raise RuntimeError("Resume cleanup or immutable checkpoint verification failed; inspect result.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--request", type=Path)
    parser.add_argument("--prepared", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        need(args.request is not None and args.prepared is None, "Preparation requires only --request")
        print(json.dumps(prepare(args.request)))
    else:
        need(args.prepared is not None and args.request is None, "Run requires only --prepared")
        run(args.prepared)


if __name__ == "__main__":
    main()
