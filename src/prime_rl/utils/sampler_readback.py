"""Own a fresh native engine lifetime for the audited final FP32 export."""

import argparse
import asyncio
import json
import math
import os
import sys
import tempfile
import time
import tomllib
import uuid
from dataclasses import asdict
from pathlib import Path

from prime_rl.utils.diagnostic_supervision import Incomplete, Stop, sha, supervise
from prime_rl.utils.rl_observation import checkpoint_manifest, digest, emit


def need(condition, message):
    if not condition:
        raise ValueError("Final sampler readback: " + message)


def save(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".readback-", delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.link(stream.name, path)
    Path(stream.name).unlink()


def pin(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def manifest(path):
    return json.loads(json.dumps(checkpoint_manifest(path), allow_nan=False))


def worker_report(output, owner, generation, checkpoint):
    path = Path(output) / "readbacks" / owner / f"generation-{generation}" / "report.json"
    report = json.loads(path.read_text())
    state = report.get("before", {})
    need(
        report.get("status") == "passed"
        and report.get("after") == state
        and state.get("owner") == owner
        and state.get("generation") == generation
        and state.get("complete") is True
        and report.get("physical_load") == {"generation": generation, "complete": True}
        and state.get("checkpoint_sha256") == checkpoint["content_sha256"]
        and report.get("checkpoint") == checkpoint
        and report.get("artifact_kind") == "hf_export",
        "worker report does not bind the selected physical load",
    )
    scope = "released_parent_upcast" if generation == 0 else "post_update_fp32"
    need(report.get("scope") == scope, "worker report has the wrong source scope")
    return {**pin(path), "content_sha256": digest(report)}


async def run_engine(engine, *, export, step, output, timeout_s):
    """The native serving port owns fencing, readback, reset and closure."""
    from prime_rl.inference.request_consistency import VllmReloadPort
    from prime_rl.utils.request_consistency import ReloadRequest, RequestConsistency

    source = manifest(export)
    owner = str(uuid.uuid4())
    port = VllmReloadPort(engine, owner)
    await port.initialize()
    initial = worker_report(output, owner, 0, source)
    gate = RequestConsistency(port, timeout_s, on_close=port.record_close, on_poison=port.record_poison)
    request = ReloadRequest(uuid.uuid4().hex, str(Path(export).resolve()), source["content_sha256"], step, 0)
    reload_result = await gate.reload(request)
    need(
        reload_result.get("status") == "completed" and reload_result.get("generation_after") == 1,
        "explicit final reload did not complete",
    )
    final = worker_report(output, owner, 1, source)
    closure = await gate.close(str(uuid.uuid4()), expected_generation=1)
    need(
        closure.get("status") == "closed" and closure.get("generation") == 1 and closure.get("closure_receipt"),
        "fresh sampler did not close its generation",
    )
    acknowledgement = emit(
        "sampler_readback_close_acknowledged",
        _durable=True,
        engine_id=owner,
        generation=1,
        closure_receipt=closure["closure_receipt"],
        reload_id=request.reload_id,
        worker_report_content_sha256=final["content_sha256"],
        checkpoint_sha256=source["content_sha256"],
    )
    need(manifest(export) == source, "final export changed during the engine lifetime")
    return {
        "engine_id": owner,
        "checkpoint_manifest": source,
        "initial_report": initial,
        "worker_report": final,
        "reload_request": asdict(request),
        "reload_result": reload_result,
        "closure": closure,
        "acknowledgement_receipt": acknowledgement,
    }


def validate_readback_config(config):
    """Reject unsupported fresh-engine readbacks without rewriting inference science."""
    need(
        config.model.dtype == "float32"
        and config.model.enforce_eager
        and config.preserve_hf_qwen3_ops
        and not config.enable_fp32_lm_head
        and config.weight_update_consistency == "request_drain"
        and config.weight_broadcast.type == "filesystem"
        and config.parallel.tp == config.parallel.dp == 1
        and config.slurm is None
        and config.deployment.type == "single_node"
        and not config.dry_run,
        "requires the native FP32 TP1 request_drain filesystem configuration",
    )
    need(
        not any(key.startswith("PRIME_RL_PARITY_") for key in config.env_vars),
        "isolated parity cannot share this engine",
    )
    need("PRIME_RL_SUPERVISOR_ID" not in config.env_vars, "configuration cannot replace process ownership")


def prepare(config_path, export, output, step):
    import tomli_w

    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.utils.config import to_toml_dict

    need(type(step) is int and step > 0, "step must identify a positive completed optimizer update")
    config = InferenceConfig.model_validate(tomllib.loads(Path(config_path).read_text()))
    validate_readback_config(config)
    metadata = json.loads((Path(export) / "config.json").read_text())
    declared = [metadata[key] for key in ("dtype", "torch_dtype") if key in metadata]
    need(declared and all(value == "float32" for value in declared), "final HF export must declare FP32")
    observation = str(uuid.uuid4())
    config.model.name = str(Path(export).resolve())
    config.output_dir = Path(output) / "native"
    config.env_vars.update(
        {
            "PRIME_RL_OBSERVATION_DIR": str(Path(output) / "observations"),
            "PRIME_RL_OBSERVATION_ID": observation,
            "PRIME_RL_OBSERVATION_REQUIRED": "1",
            "PRIME_RL_EXACT_WEIGHT_READBACK_DIR": str(Path(output) / "readbacks"),
            "PRIME_RL_EXACT_RELOAD_ARTIFACT_KIND": "hf_export",
            "TRITON_CACHE_DIR": str(Path(output) / "cache" / "triton"),
        }
    )
    path = Path(output) / "effective-inference.toml"
    with path.open("xb") as stream:
        tomli_w.dump(to_toml_dict(config), stream)
    return {
        "config_sha256": sha(config_path),
        "effective_config_sha256": sha(path),
        "checkpoint_sha256": checkpoint_manifest(export)["content_sha256"],
        "observation_id": observation,
        "step": step,
    }, config


def native_operation(config_path, export, step, output, timeout_s):
    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.inference.server import setup_vllm_env
    from prime_rl.utils.process import DEFAULT_COMMON_ENV_VARS, DEFAULT_INFERENCE_ENV_VARS

    config = InferenceConfig.model_validate(tomllib.loads(Path(config_path).read_text()))
    for key in list(os.environ):
        if key.startswith("PRIME_RL_PARITY_"):
            del os.environ[key]
    os.environ.update({**DEFAULT_COMMON_ENV_VARS, **DEFAULT_INFERENCE_ENV_VARS, **config.env_vars})
    setup_vllm_env(config)

    async def operate():
        from vllm.entrypoints.openai.api_server import build_async_engine_client

        from prime_rl.inference.vllm.server import resolve_server_args

        args = resolve_server_args(config, config.vllm_extra)
        async with build_async_engine_client(args) as engine:
            result = await run_engine(engine, export=export, step=step, output=output, timeout_s=timeout_s)
        return result

    result = {"status": "failed"}
    try:
        result = asyncio.run(operate())
        result["status"] = "passed"
    except BaseException as error:
        result = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        raise
    finally:
        save(Path(output) / "operation.json", result)


class ReadbackInspector:
    def __init__(self, output):
        self.output = Path(output)
        self.metrics = []

    def scan(self, final=False):
        path = self.output / "operation.json"
        if not path.exists():
            if final:
                raise Incomplete("Native final sampler operation did not return")
            return None
        operation = json.loads(path.read_text())
        if operation.get("status") != "passed":
            raise Stop("Native final sampler operation failed: " + str(operation.get("error")))
        need(
            operation.get("engine_id") and operation.get("closure", {}).get("status") == "closed",
            "native operation lacks its closed engine identity",
        )
        need(
            operation.get("reload_request", {}).get("expected_generation") == 0,
            "native operation reused a previous engine generation",
        )
        return {
            "status": "explicit_final_export_reload_closed",
            "engine_id": operation["engine_id"],
            "generation": 1,
            "samples_from_observed_trainer_reload": 0,
            "scope": "complete weight readback; no rollout samples requested",
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=900)
    parser.add_argument("--native-operation", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    need(math.isfinite(args.timeout_seconds) and args.timeout_seconds > 0, "timeout must be finite and positive")
    output = args.output.resolve()
    if args.native_operation:
        native_operation(args.config, args.export, args.step, output, args.timeout_seconds)
        return
    started = time.time()
    output.mkdir(parents=True, exist_ok=False)
    binding, _ = prepare(args.config, args.export, output, args.step)
    effective = output / "effective-inference.toml"
    command = [
        sys.executable,
        "-m",
        "prime_rl.utils.sampler_readback",
        "--native-operation",
        "--config",
        str(effective),
        "--export",
        str(args.export.resolve()),
        "--step",
        str(args.step),
        "--output",
        str(output),
        "--timeout-seconds",
        str(args.timeout_seconds),
    ]
    supervisor_path = output / "supervisor.json"
    supervisor = supervise(
        command,
        ReadbackInspector(output),
        started + args.timeout_seconds,
        supervisor_path,
        effective,
        binding["effective_config_sha256"],
        binding=binding,
        require_consumed_reload=False,
    )
    need(
        supervisor["outcome"] == "awaiting_independent_completion_checks"
        and supervisor["native_exit_code"] == 0
        and supervisor["owned_processes_stopped"] is True
        and supervisor["cleanup_error"] is None
        and supervisor["final_drain_error"] is None,
        "native readback lifetime did not complete cleanly; retain supervisor.json",
    )
    operation = json.loads((output / "operation.json").read_text())
    source = manifest(args.export)
    need(
        source == operation["checkpoint_manifest"] and source["content_sha256"] == binding["checkpoint_sha256"],
        "export changed after native shutdown",
    )
    need(sha(args.config) == binding["config_sha256"], "authored configuration changed")
    for generation, key in ((0, "initial_report"), (1, "worker_report")):
        need(
            worker_report(output, operation["engine_id"], generation, source) == operation[key], "worker report changed"
        )
    journals = [pin(path) for path in sorted((output / "observations").glob("*.jsonl"))]
    need(journals, "native observation journals are missing")
    report = {
        "schema_version": 1,
        "kind": "prime_rl_final_sampler_readback",
        "status": "passed",
        "classification": "UNQUALIFIED_DIAGNOSTIC",
        "release_eligible": False,
        "descendant_reuse_allowed": False,
        "export_directory": str(args.export.resolve()),
        "step": args.step,
        "config_sha256": binding["config_sha256"],
        "effective_config_sha256": binding["effective_config_sha256"],
        "observation_id": binding["observation_id"],
        "effective_config": pin(effective),
        "supervisor": pin(supervisor_path),
        "journals": journals,
        **operation,
    }
    save(output / "report.json", report)


if __name__ == "__main__":
    main()
