"""Start the authored environment servers, inspect task availability, and close them."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import tomllib
import traceback
from pathlib import Path

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.orchestrator.envs import Env, Envs, EvalEnvs, _finish_cleanup
from prime_rl.orchestrator.train_source import TrainSource, validate_exclude_tasks
from prime_rl.utils.prepare_components import _unique_object, bind


async def preflight(config: OrchestratorConfig, output: Path, *, require_finite: bool = False) -> dict:
    """Use the same startup path and exclusion semantics as training, without model requests."""
    train = Envs([Env(item) for item in config.train.env])
    evaluation = EvalEnvs(config.eval.env) if config.eval is not None else Envs([])
    report = {
        "schema_version": 1,
        "status": "failed",
        "scope": (
            "Environment startup and task availability, with cleanup of the native spawned Verifiers pool; "
            "no rollout, judge quality, model or GPU qualification."
        ),
        "require_finite": require_finite,
        "environments": [],
        "unused_exclusion_names": [],
        "cleanup_completed": False,
    }
    try:
        if not len(train) and not len(evaluation):
            raise ValueError("No training or evaluation environments configured")
        exclusions = validate_exclude_tasks(config.exclude_tasks_path) if config.exclude_tasks_path is not None else {}
        report["unused_exclusion_names"] = sorted(set(exclusions) - set(train.names))
        for group, envs in (("train", train), ("eval", evaluation)):
            await envs.start(output / "logs" / group, config.log.vf_level, config.log.json_logging)
            for env in envs:
                record = {
                    "group": group,
                    "name": env.name,
                    "env_id": env.config.env_id,
                    "external": env.config.address is not None,
                    "num_tasks": env.num_tasks,
                    "requires_group_scoring": env.requires_group_scoring,
                    "startup_timeout": env.config.startup_timeout,
                }
                report["environments"].append(record)
                if require_finite and env.num_tasks is None:
                    raise ValueError(
                        f"Env {env.name} has an infinite taskset; finite tasks required for this preflight"
                    )
                if group == "train" and env.num_tasks == 0:
                    raise ValueError(f"Training env {env.name} has no tasks")
                if group == "eval":
                    record["selected_examples"] = len(env.examples)
        if len(train):
            source = TrainSource(train, seed=config.seed, exclude_tasks=exclusions)
            for record in report["environments"]:
                if record["group"] != "train":
                    continue
                name = record["name"]
                examples = source.examples[name]
                record.update(
                    first_epoch_tasks=None if examples is None else len(examples),
                    initial_cursor=source.cursors[name],
                    excluded_indices=len(exclusions.get(name, set())),
                    full_pool_fallback=bool(
                        record["num_tasks"]
                        and len({i for i in exclusions.get(name, set()) if 0 <= i < record["num_tasks"]})
                        == record["num_tasks"]
                    ),
                )
        report["status"] = "passed"
    except BaseException:
        report["failure"] = traceback.format_exc()
        raise
    finally:

        async def cleanup():
            results = await asyncio.gather(evaluation.close(), train.close(), return_exceptions=True)
            failures = [result for result in results if isinstance(result, BaseException)]
            report["cleanup_completed"] = not failures
            if failures:
                report["status"] = "failed"
                report["cleanup_errors"] = [repr(error) for error in failures]
                raise BaseExceptionGroup("Environment preflight cleanup failed", failures)

        try:
            await _finish_cleanup(cleanup())
        except BaseException:
            report["status"] = "failed"
            report["cleanup_interruption"] = traceback.format_exc()
            raise
        finally:
            with (output / "result.json").open("x") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orchestrator", type=Path, required=True)
    parser.add_argument("--bindings", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-finite", action="store_true")
    args = parser.parse_args()
    raw = args.orchestrator.read_bytes()
    values = json.loads(args.bindings.read_text(), object_pairs_hook=_unique_object) if args.bindings else {}
    document, used = bind(tomllib.loads(raw.decode()), values)
    config = OrchestratorConfig.model_validate(document)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "inputs.json").open("x") as stream:
        json.dump(
            {
                "orchestrator_sha256": hashlib.sha256(raw).hexdigest(),
                "bound_names": sorted(used),
                "config": config.model_dump(mode="json"),
                "require_finite": args.require_finite,
            },
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")
    report = asyncio.run(preflight(config, args.output, require_finite=args.require_finite))
    print(json.dumps({"status": report["status"], "result": str(args.output / "result.json")}))


if __name__ == "__main__":
    main()
