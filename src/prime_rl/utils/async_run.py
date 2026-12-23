"""Prepare, run, audit and recover a frozen native stock-async diagnostic."""

import argparse
import json
import os
import shutil
import socket
import sys
import traceback
from pathlib import Path

from prime_rl.utils import async_checkpoint_resume as resume
from prime_rl.utils import async_run_artifacts as artifacts
from prime_rl.utils import async_run_inputs as inputs
from prime_rl.utils import async_run_snapshot as snapshot
from prime_rl.utils.async_checkpoint_supervisor import supervise
from prime_rl.utils.checkpoint_observation import need, pin, read_json, write_new

NATIVE = Path(__file__).resolve().parents[3]
SCHEMA = "prime-rl-stock-async-run-v1"
STOCK = "499fb3ddf18a64432724b13cfafdc3db3f83d589"


def safe_member(root, name):
    need(
        type(name) is str and Path(name).name == name and name not in (".", ".."),
        "Recipe members must be simple filenames",
    )
    path = Path(root) / name
    need(path.is_file() and not path.is_symlink(), f"Missing regular recipe member: {name}")
    return path


def copy_recipe(recipe_dir, destination):
    recipe = read_json(safe_member(recipe_dir, "recipe.json"))
    need(
        recipe["schema"] == "prime-rl-stock-async-recipe-v1" and recipe["source_base"] == STOCK,
        "Wrong stock recipe contract",
    )
    need(recipe.get("qualification") is False, "This bounded diagnostic is not a qualified training stack")
    names = ["recipe.json", *(recipe[key] for key in ("trainer", "orchestrator", "inference", "parent"))]
    need(len(names) == len(set(names)), "Recipe members must be distinct")
    destination.mkdir()
    for name in names:
        original = safe_member(recipe_dir, name)
        before = pin(original)
        shutil.copyfile(original, destination / name)
        need(pin(original) == pin(destination / name) == before, "Recipe changed while copying")
        (destination / name).chmod(0o444)
    destination.chmod(0o555)
    return recipe


def source_matches(attempt):
    native = Path(attempt) / "source/native"
    need(NATIVE.resolve() == native.resolve(), "Worker must execute the frozen attempt source")
    identity = snapshot.source_identity(native)
    for name, module in sys.modules.items():
        if name == "prime_rl" or name.startswith("prime_rl."):
            origin = getattr(module, "__file__", None)
            need(origin is None or Path(origin).resolve().is_relative_to(native), f"Wrong native import: {name}")
    return {key: value for key, value in identity.items() if key != "files"}


def dispatch(attempt, operation):
    attempt = Path(attempt).resolve()
    snapshot.source_identity(attempt / "source/native")
    bindings = read_json(attempt / "inputs/bindings.json")
    inputs.validate_bindings(bindings)
    if operation == "_run":
        allocation = inputs.validate_allocation(bindings, os.environ)
        write_new(
            attempt / "launch.json",
            {
                "allocation": allocation,
                "host": socket.gethostname(),
                "simulation": read_json(attempt / "prepared/plan.json").get("simulation", False),
                "scheduler_environment": {
                    key: os.environ.get(key) for key in ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_JOB_NODELIST")
                },
                "scope": "Incoming allocation selector environment; executor owns hardware/cgroup qualification. CPU-fixture selectors are synthetic when simulation is true.",
                "bindings": pin(attempt / "inputs/bindings.json"),
                "prepared_plan": pin(attempt / "prepared/plan.json"),
            },
        )
        (attempt / "launch.json").chmod(0o444)
    runtime = bindings["runtime"]
    uv = shutil.which("uv")
    need(uv is not None, "uv is required for frozen native dispatch")
    environment = inputs.role_environments(bindings, attempt / "source/native", os.environ)["orchestrator"]
    argv = [
        uv,
        "run",
        "--no-project",
        "--offline",
        "--python",
        runtime["python"],
        runtime["python"],
        "-B",
        "-m",
        "prime_rl.utils.async_run",
        operation,
        "--prepared",
        str(attempt / "prepared"),
    ]
    os.execvpe(uv, argv, environment)


def prepare(recipe_dir, bindings_path, output):
    output = Path(output).absolute()
    need(not output.exists() and not output.is_relative_to(NATIVE), "Use a fresh attempt outside the native source")
    bindings = read_json(bindings_path)
    inputs.validate_bindings(bindings)
    source = snapshot.source_identity(NATIVE)
    recipe = read_json(safe_member(recipe_dir, "recipe.json"))
    need(source["revision"] == recipe["native_revision"], "Recipe selects a different native revision")
    output.mkdir(parents=True)
    (output / "inputs").mkdir()
    copy_recipe(recipe_dir, output / "inputs/recipe")
    write_new(output / "inputs/bindings.json", bindings)
    (output / "inputs/bindings.json").chmod(0o444)
    (output / "inputs").chmod(0o555)
    snapshot.snapshot_source(NATIVE, output / "source", recipe["native_revision"])
    dispatch(output, "_prepare")


def prepare_frozen(attempt):
    attempt = Path(attempt).resolve()
    source = source_matches(attempt)
    bindings = read_json(attempt / "inputs/bindings.json")
    recipe_dir = attempt / "inputs/recipe"
    recipe = read_json(recipe_dir / "recipe.json")
    need(source["revision"] == recipe["native_revision"], "Frozen source differs from recipe")
    parent = read_json(safe_member(recipe_dir, recipe["parent"]))
    need(parent["kind"] == "released_checkpoint", "Bind an explicit released checkpoint identity")
    assets = {path: inputs.tree_pin(path) for path in bindings["paths"].values()}
    need(
        assets[bindings["paths"]["POLICY_MODEL"]] == parent["files"],
        "Parent checkpoint differs from the recipe's exact inventory",
    )
    runtime = inputs.capture_runtime(bindings)
    before, configs = inputs.derive_configs(recipe_dir, recipe, bindings, attempt)
    prepared = attempt / "prepared"
    need(not prepared.exists() and not (attempt / "output").exists(), "Preparation requires a fresh attempt")
    prepared.mkdir()
    serialized = {role: resume.write_config(prepared / f"{role}.toml", config) for role, config in configs.items()}
    write_new(
        prepared / "config-derivation.json",
        {
            "before": before,
            "after": {role: config.model_dump(mode="json") for role, config in configs.items()},
            "serialized": serialized,
            "scope": "Explicit site ports, new output paths and orchestrator observation logging; science remains in native TOMLs.",
        },
    )
    checks = inputs.template_checks(configs["orchestrator"], bindings["paths"]["POLICY_MODEL"], parent)
    write_new(prepared / "environment-inputs.json", checks)
    request = {
        "source_label": "instrumented-stock-499",
        "source_revision": source["revision"],
        "observer_revision": source["revision"],
        "launch_id": str(attempt),
        "namespace": str(attempt),
        "parent_model": bindings["paths"]["POLICY_MODEL"],
        "assets": assets,
        "runtime": runtime,
        "simulation": runtime.get("simulation", False),
        "timeout_seconds": bindings["execution"]["timeout_seconds"],
    }
    write_new(prepared / "request.json", request)
    need({path: inputs.tree_pin(path) for path in assets} == assets, "Input snapshot changed during preparation")
    plan = {
        "schema": SCHEMA,
        "qualification": False,
        "simulation": request.get("simulation", False),
        "source": source,
        "inputs": inputs.tree_pin(attempt / "inputs"),
        "files": {path.name: pin(path) for path in prepared.iterdir() if path.is_file()},
        "expected_updates": [1, 2, 3, 4],
    }
    write_new(prepared / "plan.json", plan)
    for path in prepared.iterdir():
        path.chmod(0o444)
    prepared.chmod(0o555)
    return plan


def unchanged(prepared):
    prepared = Path(prepared).resolve()
    attempt = prepared.parent
    need(prepared.name == "prepared", "Select the attempt's prepared directory")
    plan = read_json(prepared / "plan.json")
    need(plan["schema"] == SCHEMA and plan["qualification"] is False, "Wrong prepared contract")
    need(source_matches(attempt) == plan["source"], "Prepared native source identity changed")
    need(inputs.tree_pin(attempt / "inputs") == plan["inputs"], "Prepared recipe or bindings changed")
    need({path.name for path in prepared.iterdir()} == {*plan["files"], "plan.json"}, "Prepared membership changed")
    for name, expected in plan["files"].items():
        need(pin(prepared / name) == expected, f"Prepared input changed: {name}")
    request = read_json(prepared / "request.json")
    need(request["namespace"] == str(attempt), "Prepared attempt moved or was copied")
    inputs.verify_runtime(request["runtime"])
    for environment in read_json(prepared / "environment-inputs.json"):
        need(pin(Path(environment["module"])) == environment["module_pin"], "Environment implementation changed")
    need({path: inputs.tree_pin(path) for path in request["assets"]} == request["assets"], "Bound input changed")
    bindings = read_json(attempt / "inputs/bindings.json")
    recipe_dir = attempt / "inputs/recipe"
    _, derived = inputs.derive_configs(recipe_dir, read_json(recipe_dir / "recipe.json"), bindings, attempt)
    configs = {
        role: {
            "config": resume.read_validated_config(prepared / f"{role}.toml", config),
            "path": prepared / f"{role}.toml",
            "derived_pin": pin(prepared / f"{role}.toml"),
        }
        for role, config in derived.items()
    }
    return request, plan, bindings, configs


def run_frozen(prepared):
    request, plan, bindings, configs = unchanged(prepared)
    attempt = Path(prepared).parent
    need(not (attempt / "output").exists(), "Use a fresh prepared attempt; output already exists")
    (attempt / "output").mkdir()
    return supervise(
        request=request,
        configs=configs,
        environments=inputs.role_environments(bindings, NATIVE, os.environ),
        native_root=NATIVE,
        output=attempt / "output/operator",
        schema=SCHEMA,
        prepared_plan=pin(Path(prepared) / "plan.json"),
        runtime_packages=request["runtime"]["packages"],
        completion=artifacts.collect_completion,
        validate_inputs=lambda: unchanged(prepared),
        final_inputs=lambda: {"immutable_inputs_verified": bool(unchanged(prepared))},
        execution_receipt=verify_launch(prepared),
    )


def verify_launch(prepared, *, require_current_host=True):
    prepared = Path(prepared).resolve()
    path = prepared.parent / "launch.json"
    launch = read_json(path)
    bindings = read_json(prepared.parent / "inputs/bindings.json")
    need(
        launch["bindings"] == pin(prepared.parent / "inputs/bindings.json")
        and launch["prepared_plan"] == pin(prepared / "plan.json"),
        "Allocation receipt belongs to different preparation",
    )
    expected = inputs.validate_allocation(bindings, launch["allocation"]["inherited_device_environment"])
    need(expected == launch["allocation"], "Allocation receipt changed")
    need(
        not require_current_host or launch["host"] == socket.gethostname(), "Allocation receipt belongs to another host"
    )
    return pin(path)


def audit_frozen(prepared):
    prepared = Path(prepared).resolve()
    plan = read_json(prepared / "plan.json")
    if plan["schema"] == resume.SCHEMA:
        request, _ = resume.unchanged(prepared, pristine=False)
        inputs.verify_runtime(request["runtime"])
        _, derived = resume.derive_configs(request)
        configs = {
            role: {"config": resume.read_validated_config(prepared / f"{role}.toml", config)}
            for role, config in derived.items()
        }
    else:
        request, _, _, configs = unchanged(prepared)
    output = prepared.parent / "output/operator"
    report = read_json(output / "result.json")
    need(
        report["status"] == "completed" and report["cleanup_completed"] is True,
        "Run has not completed with owned cleanup; audit cannot accept it",
    )
    need(
        report["execution_receipt"] == verify_launch(prepared, require_current_host=False),
        "Native execution allocation receipt changed",
    )
    launch = read_json(prepared.parent / "launch.json")
    simulation = plan.get("simulation", False)
    need(
        type(simulation) is bool
        and report.get("simulation") is simulation
        and request.get("simulation", False) is simulation
        and launch.get("simulation") is simulation,
        "Simulation identity differs between preparation, launch and result",
    )
    need(report["runtime_packages"] == request["runtime"]["packages"], "Reported runtime packages changed")
    context = report["execution_context"]
    need(context["observed_hostname"] == launch["host"], "Execution observation host differs from launch")
    need(
        context["scheduler_environment"] == launch["scheduler_environment"],
        "Execution scheduler environment differs from launch",
    )
    need(
        all(
            process["readiness"]["observed_hostname"] == launch["host"]
            for process in report["processes"]
            if process["role"].startswith("policy-")
        ),
        "Policy readiness observation host differs from launch",
    )
    need(set(report["logs"]) == set(inputs.ROLES), "Missing native role log identities")
    for role, expected in report["logs"].items():
        need(pin(output / f"{role}.log") == expected, f"Native role log changed: {role}")
    completion = (
        resume.collect_completion(configs, output, prepared, report["processes"])
        if plan["schema"] == resume.SCHEMA
        else artifacts.collect_completion(configs, output, report["processes"])
    )
    exits = artifacts.validate_terminal(report, pin(prepared / "plan.json"), completion)
    need(
        report["source_revision"] == request["source_revision"] and report["launch_id"] == request["launch_id"],
        "Wrong native execution identity",
    )
    return {
        "schema": "prime-rl-stock-async-audit-v1",
        "status": "matched",
        "qualification": False,
        "simulation": simulation,
        "prepared": str(prepared),
        "result": pin(output / "result.json"),
        "accepted_exit_receipts": exits,
        "optimizer_steps": completion["optimizer_steps"],
        "scope": "Source/runtime/input/config identity, retained native completion and owned cleanup; no numerical, RNG, trajectory or export-equivalence qualification.",
    }


def resume_frozen(original_prepared, output):
    original_prepared, output = Path(original_prepared).resolve(), Path(output).resolve()
    need(
        read_json(original_prepared / "plan.json")["schema"] == SCHEMA,
        "Recovery starts from a completed fresh four-update attempt",
    )
    terminal = original_prepared.parent / "output/operator/result.json"
    need(
        terminal.is_file()
        and read_json(terminal).get("status") == "completed"
        and read_json(terminal).get("cleanup_completed") is True,
        "Recovery requires a completed fresh run with owned cleanup. For an incomplete run, prepare a new attempt; interrupted-checkpoint recovery is not supported.",
    )
    audit_frozen(original_prepared)
    need(
        not output.exists() and not output.is_relative_to(original_prepared.parent),
        "Resume into a separate fresh attempt",
    )
    recipe = read_json(original_prepared.parent / "inputs/recipe/recipe.json")
    output.mkdir(parents=True)
    snapshot.snapshot_source(NATIVE, output / "source", recipe["native_revision"])
    shutil.copytree(original_prepared.parent / "inputs", output / "inputs")
    write_new(
        output / "resume-from.json", {"prepared": str(original_prepared), "plan": pin(original_prepared / "plan.json")}
    )
    dispatch(output, "_resume")


def prepare_resume_frozen(attempt):
    attempt = Path(attempt).resolve()
    source = source_matches(attempt)
    origin = read_json(attempt / "resume-from.json")
    original = Path(origin["prepared"])
    need(pin(original / "plan.json") == origin["plan"], "Original prepared checkpoint identity changed")
    previous = read_json(original / "request.json")
    bindings = read_json(attempt / "inputs/bindings.json")
    trainer = original.parent / "output/trainer/checkpoints/step_2/trainer"
    progress = original.parent / "output/trainer/run_default/checkpoints/step_2/orchestrator/progress.pt"
    need(
        resume.readonly(trainer) and resume.readonly(progress.parent),
        "Bind the prior step-2 trainer and Progress directories read-only before preparing recovery",
    )
    trainer_files = inputs.tree_pin(trainer)
    need(all(resume.readonly(path) for path in trainer.iterdir()), "Prior checkpoint files must be read-only")
    copied_trainer, copied_progress = (
        attempt / "output/trainer/checkpoints/step_2/trainer",
        attempt / "output/trainer/run_default/checkpoints/step_2/orchestrator/progress.pt",
    )
    shutil.copytree(trainer, copied_trainer)
    copied_progress.parent.mkdir(parents=True)
    shutil.copyfile(progress, copied_progress)
    for directory in (copied_trainer, copied_progress.parent):
        for path in directory.iterdir():
            path.chmod(0o444)
        directory.chmod(0o555)
    runtime = inputs.capture_runtime(bindings)
    environment = inputs.role_environments(bindings, NATIVE, os.environ)
    # The native resume owner controls source imports and observation variables.
    placement = {
        role: {
            key: value
            for key, value in env.items()
            if key in inputs.DEVICE_KEYS or key in bindings["execution"]["environment"]
        }
        for role, env in environment.items()
    }
    request = {
        "schema": resume.SCHEMA,
        "source_label": "instrumented-stock-499",
        "source_revision": source["revision"],
        "observer_revision": source["revision"],
        "launch_id": str(attempt),
        "namespace": str(attempt),
        "source_inventory": {"path": str(attempt / "source/SOURCE-INVENTORY.json"), "pin": source["inventory"]},
        "baseline_configs": {
            role: {"path": str(original / f"{role}.toml"), "pin": pin(original / f"{role}.toml")}
            for role in inputs.ROLES
        },
        "parent_model": previous["parent_model"],
        "assets": previous["assets"],
        "original_checkpoint": {
            "trainer": str(trainer),
            "trainer_files": trainer_files,
            "orchestrator": str(progress),
            "orchestrator_pin": pin(progress),
        },
        "runtime": runtime,
        "simulation": previous.get("simulation", False),
        "role_environment": placement,
        "timeout_seconds": bindings["execution"]["timeout_seconds"],
        "observation_timeout_seconds": bindings["execution"]["observation_timeout_seconds"],
    }
    write_new(attempt / "resume-request.json", request)
    return resume.prepare(attempt / "resume-request.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="{prepare,run,audit,resume}")
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--recipe", type=Path, required=True)
    prepare_parser.add_argument("--bindings", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path, required=True)
    recover = commands.add_parser("resume")
    recover.add_argument("--from", dest="original", type=Path, required=True)
    recover.add_argument("--output", type=Path, required=True)
    for name in ("run", "audit", "_prepare", "_run", "_audit", "_resume", "_recover"):
        command = commands.add_parser(name)
        command.add_argument("--prepared", type=Path, required=True)
        if name == "_recover":
            command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.recipe, args.bindings, args.output)
    elif args.command in ("run", "audit"):
        dispatch(args.prepared.parent, "_" + args.command)
    elif args.command == "resume":
        # Use the original frozen owner for audit and recovery preparation.
        attempt = args.original.resolve().parent
        snapshot.source_identity(attempt / "source/native")
        bindings = read_json(attempt / "inputs/bindings.json")
        environment = inputs.role_environments(bindings, attempt / "source/native", os.environ)["orchestrator"]
        uv = shutil.which("uv")
        need(uv is not None, "uv is required for recovery")
        python = bindings["runtime"]["python"]
        os.execvpe(
            uv,
            [
                uv,
                "run",
                "--no-project",
                "--offline",
                "--python",
                python,
                python,
                "-B",
                "-m",
                "prime_rl.utils.async_run",
                "_recover",
                "--prepared",
                str(args.original.resolve()),
                "--output",
                str(args.output.absolute()),
            ],
            environment,
        )
    else:
        try:
            if args.command == "_prepare":
                result = prepare_frozen(args.prepared.parent)
            elif args.command == "_resume":
                result = prepare_resume_frozen(args.prepared.parent)
            elif args.command == "_recover":
                result = resume_frozen(args.prepared, args.output)
            elif args.command == "_audit":
                result = audit_frozen(args.prepared)
            else:
                plan = read_json(args.prepared / "plan.json")
                launch_pin = verify_launch(args.prepared)
                if plan["schema"] == resume.SCHEMA:
                    inputs.verify_runtime(read_json(args.prepared / "request.json")["runtime"])
                result = (
                    resume.run(args.prepared, execution_receipt=launch_pin)
                    if plan["schema"] == resume.SCHEMA
                    else run_frozen(args.prepared)
                )
            if args.command in ("_prepare", "_resume"):
                derived = read_json(args.prepared / "config-derivation.json")["after"]
                bindings = read_json(args.prepared.parent / "inputs/bindings.json")
                placement = bindings["execution"]
                result = {
                    "status": "prepared",
                    "prepared": str(args.prepared),
                    "parent": derived["trainer"]["model"]["name"],
                    "context_tokens": derived["trainer"]["model"]["seq_len"],
                    "updates": result["expected_updates"],
                    "batch_size": derived["orchestrator"]["batch_size"],
                    "group_size": derived["orchestrator"]["group_size"],
                    "transport": derived["trainer"]["weight_broadcast"]["type"],
                    "site": placement["site"],
                    "role_devices": {
                        role: [placement["visible_devices"][slot] for slot in slots]
                        for role, slots in placement["devices"].items()
                    },
                    "qualification": False,
                    "simulation": read_json(args.prepared / "request.json").get("simulation", False),
                }
            elif args.command == "_run":
                result = {key: result[key] for key in ("status", "qualification", "simulation", "cleanup_completed")}
                result["result"] = str(args.prepared.parent / "output/operator/result.json")
            print(json.dumps(result, indent=2))
        except BaseException:
            if args.command in ("_prepare", "_resume"):
                write_new(
                    args.prepared.parent / "preparation-failure.json",
                    {"status": "failed", "qualification": False, "failure": traceback.format_exc()},
                )
            raise


if __name__ == "__main__":
    main()
