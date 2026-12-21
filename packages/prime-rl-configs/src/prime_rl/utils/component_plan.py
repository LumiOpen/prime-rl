"""Resolve and decode a fixed native component plan without executing it."""

from __future__ import annotations

import copy
import hashlib
import ipaddress
import json
import os
import re
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel

from prime_rl.configs.algorithm import FrozenModelConfig
from prime_rl.configs.inference import InferenceConfig
from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.configs.rl import MultiNodeDeploymentConfig
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.utils.config import to_toml_dict
from prime_rl.utils.prepare_components import _bytes, _sha, _unique_object, bind, resolve
from prime_rl.utils.prepare_rl import _check_explicit
from prime_rl.utils.validation import validate_shared_tokenizer

KINDS = {
    "trainer": TrainerConfig,
    "orchestrator": OrchestratorConfig,
    "inference": InferenceConfig,
    "deployment": MultiNodeDeploymentConfig,
}
STATUS = "native_component_plan_validated"
KIND = "prime_rl_component_preparation"
PACKAGES = ("prime-rl-configs", "prime-pydantic-config", "pydantic", "renderers", "verifiers", "tomli-w")
PENDING = [
    "launch-time source, parent, data, environment and output freshness checks",
    "actual scheduler, host, device and runtime observations",
    "distributed numerical qualification and final artifact audit",
]
DEPLOYMENT_FIELDS = {
    "type",
    "num_train_nodes",
    "gpus_per_node",
    "num_infer_nodes",
    "num_infer_replicas",
    "orchestrator_on_inference",
}


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _absolute(value):
    path = Path(value)
    _need(path.is_absolute() and ".." not in path.parts, "Use absolute paths without parent traversal")
    return path


def _authored(expected, actual, path):
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key, value in expected.items():
            _need(key in actual, f"Native resolution removed explicit field: {path}.{key}")
            _authored(value, actual[key], f"{path}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            _authored(left, right, f"{path}[{index}]")
    else:
        if type(expected) is bool or type(actual) is bool:
            _need(type(expected) is type(actual), f"Native setup rewrites {path}; boolean coercion is unsupported")
        _check_explicit(expected, actual, path)


def _environment(component, values):
    forbidden = {
        "PATH",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHON_EXEC",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "PRIME_RL_SUPERVISOR_ID",
        "PRIME_RL_PORT_BASE",
        "PRIME_RL_TRAINER_RDZV_PORT",
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
        "MASTER_ADDR",
        "MASTER_PORT",
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
        "NODE_RANK",
        "GROUP_RANK",
    }
    bad = sorted(
        key
        for key in values
        if key in forbidden
        or key.startswith(
            (
                "SLURM_",
                "TORCHELASTIC_",
                "PRIME_RL_PARITY_",
                "PRIME_RL_EXACT_",
                "PRIME_RL_OBSERVATION_",
                "PRIME_RL_PREPARED_",
                "PRIME_RL_NATIVE_BF16_",
                "APPTAINERENV_",
                "SINGULARITYENV_",
            )
        )
    )
    _need(not bad, f"{component}: prepared workers own runtime, scheduler and observation controls; remove {bad}")


def _external_models(value):
    _need(
        not isinstance(value, FrozenModelConfig), "Frozen teacher/sampling services need a separate lifecycle contract"
    )
    if isinstance(value, BaseModel):
        for key in type(value).model_fields:
            item = getattr(value, key)
            if key == "judges":
                _need(not item, "Judge services need a separate lifecycle contract")
            _external_models(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in {"judges", "custom_rm", "judge_model_path", "rm_server_url"}:
                _need(not item, "Judge services need a separate lifecycle contract")
            _external_models(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _external_models(item)


def _loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def resolve_plan(documents: dict[str, dict], run_dir: Path) -> tuple[dict, dict, dict]:
    """Resolve native configs and derive logical tasks; no files, processes or GPU discovery."""
    run_dir = _absolute(run_dir)
    _need(set(documents) == set(KINDS), "Expected trainer, orchestrator, inference and deployment configs")
    documents = copy.deepcopy(documents)
    deployment = documents["deployment"]
    _need(DEPLOYMENT_FIELDS <= deployment.keys(), "Author every supported deployment field explicitly")
    _need(
        deployment.keys() <= DEPLOYMENT_FIELDS | {"nodes_per_fsdp_group"},
        "Unsupported deployment field outside the separated-component subset",
    )
    for field in ("num_train_nodes", "gpus_per_node", "num_infer_nodes", "num_infer_replicas"):
        _need(
            type(deployment[field]) is int and deployment[field] > 0, f"deployment.{field} must be a positive integer"
        )
    _need(deployment["orchestrator_on_inference"] is True, "Place the orchestrator on the policy node")
    _need(
        deployment.get("nodes_per_fsdp_group") in (None, "None"),
        "Author trainer parallelism; FSDP auto-setup is unsupported",
    )
    _need(
        deployment["num_infer_nodes"] == deployment["num_infer_replicas"] == 1,
        "The component plan owns one policy node and one service",
    )
    _need(documents["inference"].get("slurm") in (None, "None"), "Inference must not submit Slurm work")
    resolve(documents["trainer"], documents["orchestrator"], run_dir)
    _need("output_dir" not in documents["inference"], "Set inference output through the fresh preparation directory")
    submitted = {
        "trainer": {**documents["trainer"], "output_dir": str(run_dir)},
        "orchestrator": {**documents["orchestrator"], "output_dir": str(run_dir / "run_default")},
        "inference": {**documents["inference"], "output_dir": str(run_dir / "inference")},
        "deployment": deployment,
    }
    configs = {name: cls.model_validate(copy.deepcopy(submitted[name])) for name, cls in KINDS.items()}
    train, orch, infer, deploy = (configs[name] for name in KINDS)
    _need(
        infer.slurm is None and not infer.dry_run and infer.deployment.type == "single_node",
        "Inference must run locally without Slurm submission or dry-run",
    )
    _need(
        all(c.weight_broadcast.type == "filesystem" for c in (train, orch, infer)),
        "Component execution requires filesystem weight transport",
    )
    _need(
        infer.weight_update_consistency == orch.model.client.weight_update_consistency == "request_drain",
        "Policy and orchestrator must use request_drain",
    )
    _need(
        infer.parallel.tp == infer.parallel.dp == infer.api_server_count == 1,
        "Component execution supports one TP1/DP1 policy API",
    )
    native_vllm = vars(infer.to_vllm())
    # This generated default has no native config field; vllm_extra owns the choice.
    native_vllm.pop("logprobs_mode", None)
    for key, value in infer.vllm_extra.items():
        _need(
            key not in native_vllm or _same_value(value, native_vllm[key]),
            f"vllm_extra.{key} must match the native inference field's value and type",
        )
    _need(
        infer.vllm_extra.get("load_format") not in {"dummy"}, "Ordinary policy execution requires real parent weights"
    )
    orch.model.client.validate_request_consistency()
    _need(
        orch.model.client.request_drain_timeout_s == infer.request_drain_timeout_s,
        "Policy and orchestrator request-drain timeouts must agree",
    )
    client = orch.model.client
    endpoint_text = client.base_url[0]
    _need(
        all(32 < ord(char) < 127 for char in endpoint_text),
        "Policy endpoint must not contain whitespace or control characters",
    )
    endpoint = urlsplit(endpoint_text)
    _need(
        endpoint.scheme == "http"
        and _loopback(endpoint.hostname or "")
        and endpoint.port == infer.server.port
        and endpoint.path == "/v1"
        and not endpoint.query
        and not endpoint.fragment
        and endpoint.username is None
        and endpoint.password is None,
        "Policy endpoint must be a direct loopback HTTP /v1 URL at the inference port",
    )
    _need(
        infer.server.host in (None, "0.0.0.0", "::") or _loopback(infer.server.host),
        "Inference must listen on loopback or a local wildcard",
    )
    _need(
        type(documents["inference"].get("model", {}).get("max_model_len")) is int
        and infer.model.max_model_len >= orch.seq_len,
        "Author inference.model.max_model_len as an integer covering orchestrator.seq_len",
    )
    _need(
        train.model.cp == train.model.ep == train.model.dp_replicate == 1,
        "Component execution currently requires CP1/EP1 and one FSDP shard group",
    )
    world_size = deploy.num_train_nodes * deploy.gpus_per_node
    _need(orch.num_train_workers == world_size, "orchestrator.num_train_workers must equal the trainer world size")
    _need(
        type(train.max_steps) is int and train.max_steps > 0 and orch.max_steps == train.max_steps,
        "Trainer and orchestrator need the same positive finite max_steps",
    )
    _need(
        train.native_bf16 == infer.native_bf16,
        "native_bf16 requires identical explicit trainer and sampler options",
    )
    _need(
        train.native_bf16 is None or train.max_steps >= 2,
        "Native BF16 completion requires at least two updates and a post-reload sampled request",
    )
    _need(
        train.max_concurrent_runs == 1
        and train.model.lora is None
        and train.bench is None
        and not train.data.fake
        and not train.data.replay
        and train.enable_token_export,
        "Require one ordinary full-model training run with token export and no fake/replay/benchmark data",
    )
    ckpt = train.ckpt
    _need(
        ckpt is not None
        and orch.ckpt is not None
        and ckpt.resume_step is orch.ckpt.resume_step is None
        and not ckpt.weights_only
        and ckpt.weights is not None
        and not ckpt.skip_gather_master_weights
        and ckpt.weights.save_format == "safetensors"
        and ckpt.output_dir is None,
        "Require a fresh full checkpoint and safetensors HF export; implicit latest/resume is unsupported",
    )
    parent = _absolute(train.model.name)
    _need(
        str(parent) == train.model.name == orch.model.name == infer.model.name,
        "Trainer, orchestrator and policy must select the same absolute local parent",
    )
    validate_shared_tokenizer(train, orch, infer)
    tokenizer = infer.vllm_extra.get("tokenizer", infer.model.name)
    _need(
        train.tokenizer.name == orch.tokenizer.name == tokenizer == str(parent),
        "Trainer, orchestrator and policy must use the tokenizer in the pinned parent",
    )
    if train.model.compute_dtype == "float32":
        _need(
            infer.model.dtype == "float32" and infer.preserve_hf_qwen3_ops,
            "float32 trainer compute requires a float32 sampler with preserved HF operations",
        )
    for name, config in configs.items():
        if name != "deployment":
            _environment(name, config.env_vars)
    _external_models(orch)
    effective = {name: to_toml_dict(config) for name, config in configs.items()}
    for name, cls in KINDS.items():
        _authored(submitted[name], effective[name], name)
        reloaded = cls.model_validate(tomllib.loads(_bytes(effective[name]).decode()))
        _need(
            reloaded.model_dump() == configs[name].model_dump(),
            f"Native effective config changed on TOML reload: {name}",
        )
    plan = {
        "trainer_nodes": deploy.num_train_nodes,
        "gpus_per_node": deploy.gpus_per_node,
        "nodes": deploy.num_train_nodes + 1,
        "trainer_world_size": world_size,
        "max_steps": train.max_steps,
        "parent_directory": str(parent),
        "policy_endpoint": client.base_url[0],
        "tasks": [
            {
                "task": index,
                "role": "trainer",
                "trainer_ranks": list(range(index * deploy.gpus_per_node, (index + 1) * deploy.gpus_per_node)),
            }
            for index in range(deploy.num_train_nodes)
        ]
        + [{"task": deploy.num_train_nodes, "role": "policy_orchestrator", "trainer_ranks": []}],
    }
    return submitted, effective, plan


def _bind_sources(files):
    values = json.loads(files["bindings.json"], object_pairs_hook=_unique_object)
    _need(
        isinstance(values, dict) and all(isinstance(v, str) for v in values.values()),
        "Bindings must be JSON string values",
    )
    documents, used = {}, set()
    for name in KINDS:
        documents[name], names = bind(tomllib.loads(files[name + ".template.toml"].decode()), values)
        used.update(names)
    _need(used == values.keys(), "Unused bindings (check spelling or selected recipe)")
    return documents, sorted(used)


def _parent(record, directory):
    _need(
        isinstance(record, dict)
        and set(record) == {"directory", "files", "content_sha256"}
        and record["directory"] == directory,
        "Parent inventory must bind the selected parent",
    )
    files = record["files"]
    _need(isinstance(files, dict) and bool(files), "Parent inventory must contain files")
    for name, entry in files.items():
        path = Path(name)
        _need(
            isinstance(name, str)
            and name == path.as_posix()
            and not path.is_absolute()
            and ".." not in path.parts
            and name not in {"", "."},
            "Unsafe parent inventory path",
        )
        _need(
            isinstance(entry, dict)
            and set(entry) == {"sha256", "bytes"}
            and isinstance(entry["sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
            and type(entry["bytes"]) is int
            and entry["bytes"] >= 0,
            "Invalid parent file inventory",
        )
    digest = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    _need(record["content_sha256"] == digest, "Parent inventory content identity differs")
    _need(
        "config.json" in files and any(name.endswith(".safetensors") for name in files),
        "Parent inventory requires config.json and local safetensors",
    )


def _same_value(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_value(value, right[key]) for key, value in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(_same_value(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def producer_context() -> dict:
    """Observe native config source and serializer versions outside the pure decoder."""
    root = Path(__file__).parents[1]
    return {
        "module_sha256": _sha(Path(__file__).with_name("prepare_components.py").read_bytes()),
        "plan_module_sha256": _sha(Path(__file__).read_bytes()),
        "source_modules": {
            path.relative_to(root).as_posix(): _sha(path.read_bytes()) for path in sorted(root.rglob("*.py"))
        },
        "packages": {name: version(name) for name in PACKAGES},
        "python": {"implementation": sys.implementation.name, "version": list(sys.version_info[:3])},
    }


def _validate_producer(producer):
    _need(
        isinstance(producer, dict)
        and set(producer) == {"module_sha256", "plan_module_sha256", "source_modules", "packages", "python"}
        and all(
            isinstance(producer[k], str) and re.fullmatch(r"[0-9a-f]{64}", producer[k])
            for k in ("module_sha256", "plan_module_sha256")
        )
        and isinstance(producer["packages"], dict)
        and set(producer["packages"]) == set(PACKAGES)
        and all(isinstance(v, str) and v for v in producer["packages"].values()),
        "Invalid component producer identity",
    )
    modules, python = producer["source_modules"], producer["python"]
    _need(
        isinstance(modules, dict)
        and bool(modules)
        and all(
            isinstance(name, str)
            and re.fullmatch(r"(?:[A-Za-z_][A-Za-z0-9_]*/)*[A-Za-z_][A-Za-z0-9_]*\.py", name)
            and isinstance(value, str)
            and re.fullmatch(r"[0-9a-f]{64}", value)
            for name, value in modules.items()
        )
        and modules.get("utils/prepare_components.py") == producer["module_sha256"]
        and modules.get("utils/component_plan.py") == producer["plan_module_sha256"],
        "Invalid native configuration source inventory",
    )
    _need(
        isinstance(python, dict)
        and set(python) == {"implementation", "version"}
        and isinstance(python["implementation"], str)
        and bool(python["implementation"])
        and isinstance(python["version"], list)
        and len(python["version"]) == 3
        and all(type(n) is int and n >= 0 for n in python["version"]),
        "Invalid component Python identity",
    )


def decode_plan(
    handoff: dict,
    files: dict[str, bytes],
    directory: Path,
    *,
    expected_producer: dict,
    require_parent: bool = False,
) -> dict:
    """Verify supplied bytes/context and rederive a plan without reading model/data/output paths."""
    fields = {
        "schema_version",
        "kind",
        "status",
        "scope",
        "execution_supported",
        "run_dir",
        "producer",
        "bound_names",
        "files",
        "plan",
        "pending",
    }
    _need(
        isinstance(handoff, dict)
        and set(handoff) == fields
        and type(handoff["schema_version"]) is int
        and handoff["schema_version"] == 2
        and handoff["kind"] == KIND
        and handoff["status"] == STATUS
        and handoff["scope"] == "configuration_only"
        and handoff["execution_supported"] is True
        and handoff["pending"] == PENDING,
        "Expected an unexecuted schema-2 native component preparation",
    )
    run_dir = _absolute(directory) / "run"
    _need(handoff["run_dir"] == str(run_dir), "Prepared component bundle cannot be relocated")
    names = {"bindings.json"} | {
        name + suffix for name in KINDS for suffix in (".template.toml", ".toml", ".effective.toml")
    }
    if "parent.json" in files:
        names.add("parent.json")
    _need(not require_parent or "parent.json" in files, "Prepare again with --pin-parent before execution")
    _need(
        set(files) == names and isinstance(handoff["files"], dict) and set(handoff["files"]) == names,
        "Prepared component file set differs from the schema-2 contract",
    )
    for name, data in files.items():
        _need(
            isinstance(data, bytes) and _sha(data) == handoff["files"][name], f"Prepared component file changed: {name}"
        )
    producer = handoff["producer"]
    _validate_producer(producer)
    _validate_producer(expected_producer)
    differences = sorted(key for key in producer if not _same_value(producer[key], expected_producer[key]))
    _need(
        not differences,
        f"Component producer context differs: {differences}; use the selected native source and serializer runtime",
    )
    documents, used = _bind_sources(files)
    submitted, effective, plan = resolve_plan(documents, run_dir)
    _need(
        handoff["bound_names"] == used
        and json.dumps(handoff["plan"], sort_keys=True, allow_nan=False) == json.dumps(plan, sort_keys=True),
        "Component plan differs from native resolution",
    )
    for name in KINDS:
        _need(
            files[name + ".toml"] == _bytes(submitted[name])
            and files[name + ".effective.toml"] == _bytes(effective[name]),
            f"Resolved component bytes differ: {name}",
        )
    if "parent.json" in files:
        _parent(json.loads(files["parent.json"], object_pairs_hook=_unique_object), plan["parent_directory"])
    return plan


def prepare_plan(trainer, orchestrator, inference, deployment, bindings, output, *, pin_parent=False):
    """Write a schema-2 config bundle; optional parent inventory reads only local files."""
    output = Path(os.path.abspath(output))
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Preparation output must be new: {output}")
    files = {
        name + ".template.toml": path.read_bytes()
        for name, path in zip(KINDS, (trainer, orchestrator, inference, deployment), strict=True)
    }
    files["bindings.json"] = bindings.read_bytes()
    documents, used = _bind_sources(files)
    submitted, effective, plan = resolve_plan(documents, output / "run")
    values = json.loads(files["bindings.json"], object_pairs_hook=_unique_object)
    files["bindings.json"] = (json.dumps(values, sort_keys=True, indent=2) + "\n").encode()
    for name in KINDS:
        files[name + ".toml"], files[name + ".effective.toml"] = _bytes(submitted[name]), _bytes(effective[name])
    if pin_parent:
        from prime_rl.utils.rl_observation import checkpoint_manifest
        from prime_rl.utils.run_prepared import inventory

        parent_path = Path(plan["parent_directory"])
        _need(
            parent_path == parent_path.resolve(),
            "--pin-parent requires a canonical parent path; bind its resolved path",
        )
        checkpoint_manifest(parent_path)
        parent = inventory(parent_path)
        files["parent.json"] = (json.dumps(parent, sort_keys=True, indent=2) + "\n").encode()
    report = {
        "schema_version": 2,
        "kind": KIND,
        "status": STATUS,
        "scope": "configuration_only",
        "execution_supported": True,
        "run_dir": str(output / "run"),
        "bound_names": used,
        "files": {name: _sha(data) for name, data in files.items()},
        "plan": plan,
        "pending": PENDING,
        "producer": producer_context(),
    }
    decode_plan(report, files, output, expected_producer=report["producer"], require_parent=pin_parent)
    output.mkdir(parents=True, mode=0o700)
    for name, data in files.items():
        (output / name).write_bytes(data)
    (output / "handoff.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    return report
