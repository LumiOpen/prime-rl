"""Score a complete retained native cohort against its stationary parent checkpoint."""

import argparse
import asyncio
import json
import math
import os
import signal
import subprocess
import sys
import time
import tomllib
import uuid
from pathlib import Path

from prime_rl.utils import parity_capture as capture
from prime_rl.utils import parity_smoke as smoke
from prime_rl.utils.captured_rollout_data import checkpoint_identity, load_capture, read_json, same_file
from prime_rl.utils.rl_observation import checkpoint_manifest, file_identity


def training_samples(cases):
    from prime_rl.transport import TrainingSample

    return [
        TrainingSample(
            token_ids=case["token_ids"],
            mask=case["loss_mask"],
            logprobs=case["sampling_logprobs"],
            temperatures=[1.0] * len(case["token_ids"]),
            advantages=[1.0] * len(case["token_ids"]),
            env_name=case["case_id"],
        )
        for case in cases
    ]


def native_configs(request, root, cases, parent):
    import tomli_w

    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.configs.trainer import TrainerConfig
    from prime_rl.utils.config import to_toml_dict

    original = TrainerConfig.model_validate(tomllib.loads(Path(request["trainer"]).read_text()))
    training = original.model_dump(mode="json")
    training.update(max_steps=1, max_concurrent_runs=1, enable_token_export=True, ckpt=None, wandb=None)
    training["model"]["name"] = str(parent)
    training["output_dir"] = str(root / "trainer")
    training["optim"]["lr"] = 0.0
    training["scheduler"] = {"type": "constant"}
    training["weight_broadcast"] = {"type": "filesystem"}
    training["rollout_transport"] = {"type": "filesystem"}
    training["tokenizer"] = {"name": str(root / "tokenizer")}
    trainer = TrainerConfig.model_validate(training)
    capture.require(
        trainer.native_bf16 is not None
        and trainer.model.cp == 1
        and trainer.model.ep == 1
        and trainer.model.lora is None
        and not trainer.model.debug.random_init
        and trainer.data.fake is None,
        "Captured scoring requires the native BF16 HF trainer, CP1/EP1, real data/checkpoint and no LoRA",
    )
    capture.require(
        all(len(case["token_ids"]) <= trainer.model.seq_len for case in cases),
        "Trainer context is too short for a captured case; retain the full sequence",
    )
    inference = InferenceConfig.model_validate(tomllib.loads(Path(request["inference"]).read_text()))
    capture.require(
        inference.native_bf16 == trainer.native_bf16,
        "Trainer and captured sampler require the same explicit native BF16 recipe",
    )
    orch = OrchestratorConfig.model_validate(
        {
            "output_dir": str(root / "trainer" / "run_default"),
            "max_steps": 1,
            "model": {"name": str(parent)},
            "seq_len": trainer.model.seq_len,
            "batch_size": len(cases),
            "group_size": 1,
            "optim": {"lr": 0.0},
            "weight_broadcast": {"type": "filesystem"},
            "renderer": {"name": "default"},
        }
    )
    control = root / "trainer" / "run_default" / "control"
    control.mkdir(parents=True)
    (control / "orch.toml").write_text(tomli_w.dumps(to_toml_dict(orch)))
    (root / "trainer.toml").write_text(tomli_w.dumps(to_toml_dict(trainer)))
    return trainer.model_dump(mode="json"), inference.model_dump(mode="json"), original.model_dump(mode="json")


def prepare(request, output):
    from prime_rl.utils.captured_rollout_compare import conventions, load_checker, policy_from_file
    from prime_rl.utils.run_prepared import source_inventory

    capture.require(
        request["schema_version"] == 1 and request["simulation"] is False,
        "This command scores actual retained rollouts; CPU fixtures use its pure functions",
    )
    smoke.validate_devices(request["devices"])
    capture.require(
        type(request["timeout_seconds"]) in (int, float)
        and math.isfinite(request["timeout_seconds"])
        and request["timeout_seconds"] > 0,
        "Set a finite positive trainer timeout",
    )
    smoke.validate_producer_revisions(request["runtime"])
    root = Path(output).resolve()
    capture.require(not root.exists(), "Use a new output directory; previous attempts remain evidence")
    cohort = load_capture(request["screen"], request["observations"])
    cases = [case for group in cohort["groups"] for case in group["cases"]]
    parent = checkpoint_identity(cohort["inputs"]["parent"])
    capture.require(
        checkpoint_identity(checkpoint_manifest(request["checkpoint"])) == parent,
        "Scoring checkpoint differs from the captured policy parent",
    )
    root.mkdir(parents=True, mode=0o700)
    smoke.write_json(root / "request.json", request)
    smoke.write_json(root / "captured.json", cohort)
    inputs = [Path(request[key]).resolve() for key in ("trainer", "inference", "tolerance", "comparator")]
    inputs += [Path(request["sampling_convention"]).resolve()] if request.get("sampling_convention") else []
    input_pins = {str(path): file_identity(path) for path in inputs}
    capture.require(
        input_pins[str(Path(request["comparator"]).resolve())]["sha256"] == request["comparator_sha256"],
        "Comparator source differs from its requested pin",
    )
    checker = load_checker(request)
    policy = policy_from_file(request["tolerance"])
    capture.require(
        len(cases) >= policy["min_cases"]
        and all(sum(case["loss_mask"]) >= policy["min_tokens_per_case"] for case in cases),
        "Original tolerance minimum coverage is not met by this retained population",
    )
    if request.get("sampling_convention"):
        capture.require(
            read_json(request["sampling_convention"])["native_source_sha256"]
            == cohort["inputs"]["source"]["content_sha256"],
            "Source-derived sampling convention must bind the captured native source",
        )
    conventions(request, cases, checker)
    smoke.snapshot(request["checkpoint"], root / "parent")
    tokenizer = smoke.snapshot(request["tokenizer"], root / "tokenizer", tokenizer=True)
    capture.require(
        checkpoint_identity(checkpoint_manifest(root / "parent")) == parent,
        "Copied parent differs from captured policy",
    )
    trainer, inference, original = native_configs(request, root, cases, root / "parent")
    capture.require(
        trainer["model"]["seq_len"] == cohort["inputs"]["effective_config"]["seq_len"],
        "Use the captured cohort's full authored context",
    )
    for engine in cohort["engines"].values():
        capture.require(
            engine["native"][0]["process"]["recipe"] == trainer["native_bf16"],
            "Actual captured sampler recipe differs from requested trainer recipe",
        )
    template_path = root / "tokenizer" / "chat_template.jinja"
    template = (
        template_path.read_text()
        if template_path.exists()
        else read_json(root / "tokenizer" / "tokenizer_config.json")["chat_template"]
    )
    runtime = smoke.runtime_profiles(
        request["runtime"],
        trainer,
        inference,
        {"trainer": request["devices"], "sampler": list(range(len(cohort["engines"])))},
    )
    source = source_inventory()
    capture.require(
        source["git_commit"] in (None, request["runtime"]["trainer"]["producer_revision"]),
        "Trainer revision differs from this checkout",
    )
    capture.require(
        cohort["inputs"]["source"]["git_commit"] in (None, request["runtime"]["sampler"]["producer_revision"]),
        "Sampler revision differs from captured source",
    )
    effective = {"trainer": trainer, "inference": inference, "source_trainer": original}
    smoke.write_json(root / "effective-configs.json", effective)
    plan = {
        "schema_version": 1,
        "kind": "native_captured_rollout_scoring",
        "simulation": False,
        "observation_id": str(uuid.uuid4()),
        "checkpoint": "sha256:" + parent,
        "tokenizer": capture.digest(tokenizer["files"]),
        "chat_template": capture.digest(template),
        "case_ids": [case["case_id"] for case in cases],
        "runtime": runtime,
        "source": source,
        "input_pins": input_pins,
        "prepared_pins": {
            str(path): file_identity(path)
            for path in (
                root / "request.json",
                root / "captured.json",
                root / "effective-configs.json",
                root / "trainer.toml",
                root / "trainer" / "run_default" / "control" / "orch.toml",
            )
        },
        "scope": "All retained tokens before the first optimizer action. Unit diagnostic advantages and zero LR; no GRPO or learning-quality claim.",
    }
    smoke.write_json(root / "plan.json", plan)
    return plan


def unchanged(plan):
    from prime_rl.utils.run_prepared import source_inventory

    capture.require(source_inventory() == plan["source"], "Native scoring source changed during execution")
    for path, pin in {**plan["input_pins"], **plan["prepared_pins"]}.items():
        capture.require(same_file(file_identity(path), pin), "Prepared scoring input changed: " + path)


def run(request, root, plan):
    from prime_rl.transport import TrainingBatch
    from prime_rl.transport.filesystem import FileSystemTrainingBatchSender

    smoke.require_rocm()
    capture.require(
        "PRIME_RL_PARITY_PLAN" not in os.environ,
        "Captured scoring uses ordinary native observations; remove PRIME_RL_PARITY_PLAN",
    )
    capture.require(
        signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0), "Run in a dedicated process without an existing alarm"
    )
    root = Path(root).resolve()
    unchanged(plan)
    cohort = read_json(root / "captured.json")
    cases = [case for group in cohort["groups"] for case in group["cases"]]
    observation = {
        "PRIME_RL_OBSERVATION_DIR": str(root / "observations"),
        "PRIME_RL_OBSERVATION_ID": plan["observation_id"],
        "PRIME_RL_OBSERVATION_REQUIRED": "1",
    }
    inherited = {key: os.environ.get(key) for key in observation}
    try:
        os.environ.update(observation)
        asyncio.run(
            FileSystemTrainingBatchSender(root / "trainer" / "run_default").send(
                TrainingBatch(examples=training_samples(cases), step=1)
            )
        )
    finally:
        for key, value in inherited.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    processes, receipts, errors = [], [], []
    result = {"status": "failed", "processes": receipts, "cleanup_completed": False}
    started = time.monotonic()
    previous = signal.signal(signal.SIGALRM, smoke.deadline_expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, request["timeout_seconds"])
        environment = {**smoke.devices_environment(request["devices"]), **observation}
        process = smoke.start_owned(
            "trainer",
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node",
                str(len(request["devices"])),
                "--module",
                "prime_rl.entrypoints.trainer",
                "@",
                str(root / "trainer.toml"),
            ],
            "trainer",
            environment,
            root,
            processes,
            receipts,
        )
        capture.require(
            smoke.wait_owned(process, request["timeout_seconds"]) == 0,
            "Native trainer failed; inspect trainer.log in the retained attempt",
        )
        unchanged(plan)
        capture.require(
            "sha256:" + checkpoint_identity(checkpoint_manifest(root / "parent")) == plan["checkpoint"],
            "Parent checkpoint changed during scoring",
        )
        result["status"] = "captured"
    except BaseException as error:
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        try:
            with smoke.blocked_shutdown_signals():
                signal.setitimer(signal.ITIMER_REAL, 0)
                for process, receipt in zip(processes, receipts, strict=True):
                    try:
                        smoke.stop(process)
                    except (OSError, subprocess.TimeoutExpired) as error:
                        errors.append(str(error))
                    receipt["returncode"] = process.returncode
                    receipt["log"] = file_identity(root / "trainer.log")
                result.update(
                    cleanup_completed=not errors, cleanup_errors=errors, elapsed_seconds=time.monotonic() - started
                )
                smoke.write_json(root / "processes.json", result)
        finally:
            signal.signal(signal.SIGALRM, previous)
    capture.require(not errors, "Owned trainer cleanup failed; inspect processes.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prepare-only", action="store_true", help="Validate and seal inputs without starting GPU processes"
    )
    args = parser.parse_args()
    previous = signal.signal(signal.SIGTERM, smoke.interrupted)
    try:
        request = read_json(args.request)
        plan = prepare(request, args.output)
        if args.prepare_only:
            print(
                json.dumps({"status": "prepared", "plan": str(args.output / "plan.json"), "numerical_check_run": False})
            )
        else:
            from prime_rl.utils.captured_rollout_compare import collect

            run(request, args.output, plan)
            result = collect(args.output)
            print(
                json.dumps(
                    {
                        "status": result["status"],
                        "settings_evidence": result["settings_evidence"],
                        "qualification": result["qualification"],
                        "ambiguous_request_attribution": result["ambiguous_request_attribution"],
                        "report": str(args.output / "result.json"),
                    }
                )
            )
            if result["status"] != "passed":
                raise SystemExit(2)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
