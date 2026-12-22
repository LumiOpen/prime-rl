"""Run a prepared native RL configuration and retain an unqualified completion receipt."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import tomllib
import uuid
from pathlib import Path

from prime_rl.utils.diagnostic_supervision import sha, supervise
from prime_rl.utils.rl_observation import checkpoint_manifest, digest, read_journals, verify
from prime_rl.utils.rl_observation import file_identity as pin

CONTROL_ENV = {
    "PYTHON_EXEC",
    "PRIME_RL_SUPERVISOR_ID",
    "PRIME_RL_OBSERVATION_DIR",
    "PRIME_RL_OBSERVATION_ID",
    "PRIME_RL_OBSERVATION_REQUIRED",
    "PRIME_RL_PORT_BASE",
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(directory, names=None):
    """Content identity plus exact file set; large artifacts are streamed."""
    directory = Path(directory).resolve()
    paths = sorted(directory.rglob("*")) if names is None else [directory / name for name in sorted(names)]
    need(not any(p.is_symlink() and p.is_dir() for p in paths), "Directory symlinks are not supported")
    files = {}
    for path in paths:
        if path.is_dir():
            continue
        need(path.is_file(), f"Missing or non-regular artifact: {path}")
        value = pin(path)
        files[str(path.relative_to(directory))] = {k: value[k] for k in ("sha256", "bytes")}
    need(files, f"Empty artifact directory: {directory}")
    if names is None:
        need(
            {str(p.relative_to(directory)) for p in directory.rglob("*") if not p.is_dir()} == files.keys(),
            f"Artifact file set changed while hashing: {directory}",
        )
    return {"directory": str(directory), "files": files, "content_sha256": digest(files)}


def source_inventory():
    root = Path(__file__).resolve().parents[3]
    paths = [root / "pyproject.toml", root / "uv.lock"]
    for name in ("src", "packages"):
        paths += [
            path for path in (root / name).rglob("*") if "__pycache__" not in path.parts and path.suffix != ".pyc"
        ]
    need(all(path.resolve().is_relative_to(root) for path in paths), "Native source symlink escapes its checkout")
    need(
        not any(path.is_symlink() and path.is_dir() for path in paths),
        "Native source directory symlinks are unsupported",
    )
    names = {str(path.relative_to(root)) for path in paths if not path.is_dir()}
    result = inventory(root, names)
    commit = None
    if (root / ".git").exists():
        top = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--show-toplevel"], text=True).strip()
        need(Path(top).resolve() == root, "Source checkout does not own its Git identity")
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    return {
        "checkout": result["directory"],
        "git_commit": commit,
        "files": result["files"],
        "submodules": {},
        "content_sha256": digest({"files": result["files"], "submodules": {}}),
        "scope": "native_source_files; installed dependency and environment proof is separate",
    }


def validate_environment(config):
    layers = [
        os.environ,
        config.env_vars,
        config.trainer.env_vars,
        config.orchestrator.env_vars,
        config.inference.env_vars,
    ]
    for index, layer in enumerate(layers):
        forbidden = sorted(
            key
            for key in layer
            if key in CONTROL_ENV
            or key.startswith(("PRIME_RL_PARITY_", "PRIME_RL_EXACT_", "PRIME_RL_OBSERVATION_"))
            or (index > 0 and key in {"PATH", "PYTHONPATH", "PYTHONHOME"})
        )
        need(not forbidden, f"Prepared runs own observation/process controls; remove {forbidden}")


def runtime_identity(root):
    modules = (
        "prime_rl.entrypoints.rl",
        "prime_rl.entrypoints.inference",
        "prime_rl.entrypoints.orchestrator",
        "prime_rl.trainer.rl.train",
    )
    origins = {}
    for module in modules:
        spec = importlib.util.find_spec(module)
        expected = root / "src" / (module.replace(".", "/") + ".py")
        need(
            spec is not None and spec.origin is not None and Path(spec.origin).resolve() == expected,
            f"Selected runtime imports {module} outside the pinned native checkout",
        )
        origins[module] = pin(expected)
    return {
        "python_executable": str(Path(sys.executable).absolute()),
        "python_prefix": sys.prefix,
        "module_origins": origins,
    }


def prepare_run(directory):
    from prime_rl.configs.rl import RLConfig
    from prime_rl.utils.config import to_toml_dict
    from prime_rl.utils.pathing import get_ckpt_dir, get_step_path, get_weights_dir
    from prime_rl.utils.prepare_components import _unique_object, bind
    from prime_rl.utils.prepare_rl import _bytes, merge_site, resolve

    directory = Path(directory).resolve()
    handoff = json.loads((directory / "handoff.json").read_text(), object_pairs_hook=_unique_object)
    if handoff.get("schema_version") == 2 and handoff.get("kind") == "prime_rl_component_preparation":
        from prime_rl.utils.run_prepared_components import prepare_component_run

        return prepare_component_run(directory)[0]
    need(
        handoff.get("schema_version") == 1 and handoff.get("status") == "native_combined_config_validated",
        "Expected prepare_rl handoff.json",
    )
    need("parent.json" in handoff["files"], "Prepare again with --pin-parent to bind the local model before execution")
    names = {"rl.template.toml", "site.toml", "bindings.json", "rl.toml", "rl.effective.toml", "parent.json"}
    need(set(handoff["files"]) == names, "Prepared file set is not the native prepare_rl bundle")
    for name, expected in handoff["files"].items():
        need(sha(directory / name) == expected, f"Prepared file changed: {name}")
    run_dir = directory / "run"
    need(handoff["run_dir"] == str(run_dir), "Prepared bundle cannot be relocated")
    for name in ("run", "observations", "run-completion.json", "run-lifecycle.json", "final-readback.toml"):
        need(
            not (directory / name).exists() and not (directory / name).is_symlink(),
            f"Prepared run must be fresh; prepare a new directory: {directory / name}",
        )
    bindings = json.loads((directory / "bindings.json").read_text(), object_pairs_hook=_unique_object)
    science, _ = bind(tomllib.loads((directory / "rl.template.toml").read_text()), bindings)
    site, _ = bind(tomllib.loads((directory / "site.toml").read_text()), bindings)
    submitted, effective = resolve(merge_site(science, site), run_dir)
    need(_bytes(submitted) == (directory / "rl.toml").read_bytes(), "Submitted config differs from preparation")
    need(_bytes(effective) == (directory / "rl.effective.toml").read_bytes(), "Native effective config changed")
    config = RLConfig.model_validate(submitted)
    need(to_toml_dict(config) == effective, "Effective config no longer resolves identically")
    need(
        config.deployment.type == "single_node" and config.slurm is None and not config.dry_run,
        "Prepared completion currently supports execution inside one allocated node",
    )
    need(
        config.inference is not None and config.rm_inference is None,
        "Prepared completion requires one managed inference service",
    )
    need(
        config.deployment.num_train_gpus > 0 and config.deployment.num_infer_gpus > 0,
        "Prepared completion requires positive trainer and inference GPU counts",
    )
    need(
        all(
            component.weight_broadcast is not None and component.weight_broadcast.type == "filesystem"
            for component in (config.trainer, config.inference, config.orchestrator)
        )
        and config.inference.weight_update_consistency == "request_drain",
        "Prepared completion requires filesystem request_drain observation",
    )
    need(
        len(config.orchestrator.model.client.base_url) == config.orchestrator.model.client.request_drain_replicas == 1,
        "Combined prepared runs require one direct policy endpoint",
    )
    trainer = config.trainer
    need(
        trainer.max_concurrent_runs == 1 and trainer.model.lora is None and trainer.bench is None,
        "Prepared completion requires a single full-model training run",
    )
    need(not trainer.data.fake and not trainer.data.replay, "Prepared completion requires ordinary sampled data")
    need(
        trainer.enable_token_export,
        "Set trainer.enable_token_export=true in the recipe so sampled tokens can be joined to every training step",
    )
    steps = trainer.max_steps
    need(
        type(steps) is int and steps > 0 and config.orchestrator.max_steps == steps,
        "Trainer and orchestrator must share a positive max_steps",
    )
    need(
        trainer.native_bf16 is None or steps >= 2,
        "Native BF16 completion requires at least two steps and an actual post-reload sampled request",
    )
    ckpt = trainer.ckpt
    need(
        ckpt is not None
        and ckpt.resume_step is None
        and not ckpt.weights_only
        and ckpt.weights is not None
        and not ckpt.skip_gather_master_weights
        and ckpt.weights.save_format == "safetensors",
        "Prepared completion requires a fresh full checkpoint and safetensors HF export",
    )
    need(
        ckpt.output_dir is None and trainer.output_dir.resolve() == run_dir,
        "Prepared checkpoint outputs must belong to the fresh run",
    )
    parents = [Path(component.model.name).resolve() for component in (trainer, config.inference, config.orchestrator)]
    need(
        all(path == parents[0] and path.is_dir() for path in parents),
        "Trainer, inference and orchestrator must use the same local parent directory",
    )
    validate_environment(config)
    checkpoint_manifest(parents[0])
    root = Path(__file__).resolve().parents[3]
    need(
        Path(inspect.getfile(RLConfig)).resolve().is_relative_to(root),
        "Native configuration package must come from the selected source checkout",
    )
    source = source_inventory()
    runtime = runtime_identity(root)
    parent = inventory(parents[0])
    need(
        parent == json.loads((directory / "parent.json").read_text(), object_pairs_hook=_unique_object),
        "Parent changed after preparation; prepare a fresh run against the intended parent",
    )
    readback_config = None
    readback_scope = "not_required_by_current_postrun_contract"
    if trainer.model.compute_dtype == "float32":
        from prime_rl.utils.sampler_readback import validate_readback_config

        readback = config.inference.model_copy(deep=True)
        readback.env_vars = {**config.env_vars, **config.inference.env_vars}
        validate_readback_config(readback)
        readback_path = directory / "final-readback.toml"
        with readback_path.open("xb") as stream:
            stream.write(_bytes(to_toml_dict(readback)))
        readback_config = pin(readback_path)
        readback_scope = "native_fp32_final_export_readback"
    configured = {
        "max_steps": steps,
        "trainer_ranks": list(range(config.deployment.num_train_gpus)),
        "checkpoint_path": str(get_step_path(get_ckpt_dir(run_dir), steps) / "trainer"),
        "export_path": str(get_step_path(get_weights_dir(run_dir), steps)),
        "parent_directory": str(parents[0]),
        "native_bf16": trainer.native_bf16.model_dump() if trainer.native_bf16 is not None else None,
    }
    return {
        "schema_version": 1,
        "kind": "prime_rl_run_completion",
        "status": "failed",
        "qualification": "unassessed",
        "qualified": False,
        "release_eligible": False,
        "descendant_reuse": False,
        "optimizer_completion_verified": False,
        "export_and_evaluation_verified": False,
        "prepared": {
            "directory": str(directory),
            "handoff": pin(directory / "handoff.json"),
            "submitted_config": pin(directory / "rl.toml"),
            "effective_config": pin(directory / "rl.effective.toml"),
            "files": handoff["files"],
            "run_dir": str(run_dir),
        },
        "source": source,
        "runtime": runtime,
        "parent": parent,
        "configured": configured,
        "readback_config": readback_config,
        "readback_scope": readback_scope,
        "observation_id": str(uuid.uuid4()),
        "observation_directory": str(directory / "observations"),
        "updates": None,
        "artifacts": None,
        "final_saves": None,
        "observation": None,
        "observation_journals": None,
        "lifecycle": None,
        "failure": None,
    }


def join_completion(rows, observation_id, configured, runtime=None, *, rank_owners=None):
    """Join actual post-optimizer and final-save events, without inspecting tensors."""
    from prime_rl.utils.checkpoint_recovery import first_step

    need(rows and all(row["observation_id"] == observation_id for row in rows), "Wrong observation identity")
    relevant = [row for row in rows if row["event"].startswith("prepared_trainer_")]
    ranks, steps = configured["trainer_ranks"], configured["max_steps"]
    start = first_step(configured)
    need(
        ranks and ranks == list(range(len(ranks))) and type(steps) is int and steps > 0,
        "Invalid configured update horizon or ranks",
    )
    expected_events = {
        "prepared_trainer_started",
        "prepared_trainer_optimizer_step",
        "prepared_trainer_final_checkpoint",
        "prepared_trainer_final_export",
    }
    need(
        all(
            row["event"] in expected_events
            and type(row["payload"].get("rank")) is int
            and row["payload"]["rank"] in ranks
            and type(row["payload"].get("world_size")) is int
            and row["payload"]["world_size"] == len(ranks)
            for row in relevant
        ),
        "Unexpected trainer event, rank or world size",
    )
    updates, saves, owners = [], [], set()
    for rank in ranks:
        rank_rows = [row for row in relevant if row["payload"]["rank"] == rank]
        owners_for_rank = {(row["host"], row["pid"]) for row in rank_rows}
        need(
            len(owners_for_rank) == 1 and not owners.intersection(owners_for_rank),
            f"Rank {rank} lacks a unique trainer process",
        )
        owners.update(owners_for_rank)
        rank_rows.sort(key=lambda row: row["sequence"])
        expected = (
            ["prepared_trainer_started"]
            + ["prepared_trainer_optimizer_step"] * (steps - start + 1)
            + ["prepared_trainer_final_checkpoint", "prepared_trainer_final_export"]
        )
        need(
            [row["event"] for row in rank_rows] == expected,
            f"Rank {rank} has incomplete or duplicate completion events",
        )
        need(
            rank_rows[0]["payload"].get("parent") == configured["parent_directory"],
            f"Rank {rank} started from a different parent",
        )
        rank_runtime = runtime
        if rank_owners is not None:
            owner = rank_owners[rank]
            started = rank_rows[0]
            attribution = started["payload"].get("prepared_worker")
            need(
                started["host"] == owner["host"]
                and str(started["pid"]) in owner["owned_processes"]
                and digest(attribution)
                == digest(
                    {**owner["attribution"], "pid_start_ticks": owner["owned_processes"].get(str(started["pid"]))}
                ),
                f"Rank {rank} does not belong to its observed task/process placement",
            )
            rank_runtime = owner["runtime"]
        if rank_runtime is not None:
            need(
                rank_rows[0]["payload"].get("trainer_module")
                == rank_runtime["module_origins"]["prime_rl.trainer.rl.train"]
                and rank_rows[0]["payload"].get("python_executable") == rank_runtime["python_executable"]
                and rank_rows[0]["payload"].get("python_prefix") == rank_runtime["python_prefix"],
                f"Rank {rank} executed a different trainer source or Python interpreter",
            )
        step_rows = rank_rows[1:-2]
        need(
            [row["payload"].get("step") for row in step_rows] == list(range(start, steps + 1)),
            f"Rank {rank} optimizer steps differ from the configured horizon",
        )
        for row in step_rows:
            need(type(row["payload"]["step"]) is int, "Optimizer step must be an integer")
            updates.append({"rank": rank, "step": row["payload"]["step"], "receipt": row["receipt"]})
        ckpt, export = rank_rows[-2:]
        for row, key in ((ckpt, "checkpoint_path"), (export, "export_path")):
            need(
                type(row["payload"].get("step")) is int
                and row["payload"]["step"] == steps
                and row["payload"].get("path") == configured[key],
                f"Rank {rank} final save does not match {key}",
            )
        saves.append(
            {"rank": rank, "step": steps, "checkpoint_receipt": ckpt["receipt"], "export_receipt": export["receipt"]}
        )
    result = {"status": "observed_optimizer_steps", "steps": steps, "ranks": ranks, "receipts": updates}
    if start > 1:
        result.update(first_step=start, attempt_updates=steps - start + 1)
    return result, saves


def stat_snapshot(report):
    paths = [Path(report["source"]["checkout"]) / name for name in report["source"]["files"]]
    paths += [Path(report["parent"]["directory"]) / name for name in report["parent"]["files"]]
    paths += [Path(report["prepared"]["directory"]) / name for name in report["prepared"]["files"]]
    paths += [Path(report["prepared"]["handoff"]["path"])]
    if report["readback_config"] is not None:
        paths.append(Path(report["readback_config"]["path"]))
    return {
        str(path): (
            path.stat().st_dev,
            path.stat().st_ino,
            path.stat().st_size,
            path.stat().st_mtime_ns,
            path.stat().st_ctime_ns,
        )
        for path in paths
    }


class CompletionInspector:
    def __init__(self, report):
        self.report = report
        self.stats = stat_snapshot(report)
        self.metrics = []

    def scan(self, final=False):
        need(
            stat_snapshot(self.report) == self.stats,
            "Prepared config, native source or parent changed during execution",
        )
        if not final:
            return None
        return verify(self.report["observation_directory"], self.report["observation_id"])


def collect_completion(report, lifecycle, *, rank_owners=None, observation=None):
    from prime_rl.utils.checkpoint_recovery import first_step, join_recovery

    need(
        lifecycle["outcome"] == "awaiting_independent_completion_checks"
        and lifecycle["native_exit_code"] == 0
        and lifecycle["owned_processes_stopped"] is True
        and lifecycle["cleanup_error"] is None
        and lifecycle["final_drain_error"] is None,
        f"Native lifecycle did not complete: {lifecycle.get('reason')}",
    )
    directory = Path(report["prepared"]["directory"])
    for name, expected in report["prepared"]["files"].items():
        need(sha(directory / name) == expected, f"Prepared file changed during execution: {name}")
    need(pin(report["prepared"]["handoff"]["path"]) == report["prepared"]["handoff"], "Prepared handoff changed")
    if report["readback_config"] is not None:
        need(pin(report["readback_config"]["path"]) == report["readback_config"], "Native readback config changed")
    need(source_inventory() == report["source"], "Native source changed during execution")
    need(inventory(report["parent"]["directory"]) == report["parent"], "Parent changed during execution")
    if observation is None:
        observation = verify(report["observation_directory"], report["observation_id"])
    from prime_rl.utils.rl_observation import consistency_engines, terminal_consistency_complete

    need(
        observation["weight_update_consistency"] == "request_drain"
        and terminal_consistency_complete(observation["request_consistency"])
        and len(consistency_engines(observation["request_consistency"]))
        == report["configured"].get("policy_replicas", 1),
        "Native training observation is not closed",
    )
    report["observation"] = observation
    need(
        {row["step"] for row in observation["joined_samples"]}
        == set(range(first_step(report["configured"]), report["configured"]["max_steps"] + 1)),
        "Closed observation does not cover every configured training step",
    )
    report["updates"], report["final_saves"] = join_completion(
        read_journals(report["observation_directory"]),
        report["observation_id"],
        report["configured"],
        report["runtime"],
        rank_owners=rank_owners,
    )
    from prime_rl.utils.native_bf16_completion import join_native_completion

    report["native_bf16"] = join_native_completion(read_journals(report["observation_directory"]), report["configured"])
    recovery = join_recovery(read_journals(report["observation_directory"]), report["configured"])
    if recovery is not None:
        report["recovery"] = recovery
    from prime_rl.utils.nccl_observation import verify_transfers

    transfers = verify_transfers(
        read_journals(report["observation_directory"]), observation_id=report["observation_id"]
    )
    if transfers:
        report["transfer_receipts"] = [
            {
                "transfer_id": identity,
                "trainer_receipt": row["receipt"],
                "files": inventory(row["payload"]["transfer"]["directory"]),
            }
            for identity, row in sorted(transfers.items(), key=lambda item: item[1]["payload"]["step"])
        ]
    checkpoint = inventory(report["configured"]["checkpoint_path"])
    need(
        ".metadata" in checkpoint["files"] and any(name.endswith(".distcp") for name in checkpoint["files"]),
        "Final full checkpoint is missing DCP metadata or shards",
    )
    checkpoint_manifest(report["configured"]["export_path"])
    export = inventory(report["configured"]["export_path"])
    need("config.json" in export["files"], "Final HF export is missing model configuration")
    report["artifacts"] = {"checkpoint": checkpoint, "export": export}
    report["observation_journals"] = inventory(report["observation_directory"])
    report["status"] = "completed"


def write_report(path, report):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".run-completion-", delete=False) as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def run(directory, timeout_seconds):
    need(math.isfinite(timeout_seconds) and timeout_seconds > 0, "--timeout-seconds must be finite and positive")
    handoff = json.loads((Path(directory) / "handoff.json").read_text())
    if handoff.get("schema_version") == 2 and handoff.get("kind") == "prime_rl_component_preparation":
        from prime_rl.utils.run_prepared_components import run_components

        return run_components(Path(directory).resolve(), timeout_seconds)
    report = prepare_run(directory)
    directory = Path(report["prepared"]["directory"])
    output = directory / "run-completion.json"
    with output.open("x") as stream:
        json.dump(report, stream)
    lifecycle_path = directory / "run-lifecycle.json"
    try:
        inspector = CompletionInspector(report)
        command = [sys.executable, "-m", "prime_rl.entrypoints.rl", "@", report["prepared"]["submitted_config"]["path"]]
        binding = {
            "prepared_handoff_sha256": report["prepared"]["handoff"]["sha256"],
            "submitted_config_sha256": report["prepared"]["submitted_config"]["sha256"],
            "effective_config_sha256": report["prepared"]["effective_config"]["sha256"],
            "source_content_sha256": report["source"]["content_sha256"],
            "parent_content_sha256": report["parent"]["content_sha256"],
            "observation_id": report["observation_id"],
        }
        env = dict(
            os.environ,
            PRIME_RL_OBSERVATION_DIR=report["observation_directory"],
            PRIME_RL_OBSERVATION_ID=report["observation_id"],
            PRIME_RL_OBSERVATION_REQUIRED="1",
        )
        lifecycle = supervise(
            command,
            inspector,
            time.time() + timeout_seconds,
            lifecycle_path,
            report["prepared"]["submitted_config"]["path"],
            report["prepared"]["submitted_config"]["sha256"],
            env=env,
            binding=binding,
            require_consumed_reload=False,
        )
        report["lifecycle"] = pin(lifecycle_path)
        collect_completion(report, lifecycle)
    except Exception as error:
        report["failure"] = f"{type(error).__name__}: {error}"
    finally:
        write_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        required=True,
        help="Native process lifetime; cleanup, final observation and artifact collection follow",
    )
    args = parser.parse_args()
    try:
        report = run(args.prepared, args.timeout_seconds)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    summary = {
        "status": report["status"],
        "completion_report": str(Path(report["prepared"]["directory"]) / "run-completion.json"),
        "parent": report["parent"]["directory"],
        "optimizer_steps_observed": None if report["updates"] is None else report["updates"]["steps"],
        "qualification": report["qualification"],
        "qualified": report["qualified"],
        "release_eligible": report["release_eligible"],
        "failure": report["failure"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    if report["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
