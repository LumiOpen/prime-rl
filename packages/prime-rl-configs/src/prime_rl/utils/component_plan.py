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
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.utils.component_services import (
    ComponentDeploymentConfig,
    deployment_class,
    endpoint,
    judge_references,
    kinds,
    replica_configs,
    reserved_ports,
)
from prime_rl.utils.config import to_toml_dict
from prime_rl.utils.prepare_components import _bytes, _sha, _unique_object, bind, resolve
from prime_rl.utils.prepare_rl import _check_explicit
from prime_rl.utils.validation import validate_shared_tokenizer

KINDS = {
    "trainer": TrainerConfig,
    "orchestrator": OrchestratorConfig,
    "inference": InferenceConfig,
    "deployment": ComponentDeploymentConfig,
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
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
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


def _external_models(value, judge=None):
    if judge is not None and isinstance(value, BaseModel) and getattr(value, "id", None) == "rubric-judge-env":
        document = value.model_dump()
        judge_references(document, judge["model"], judge["endpoint"])
        for key in ("custom_rm", "judge_model_path", "rm_server_url"):
            document["args"].pop(key)
        _external_models(document)
        return
    _need(
        not isinstance(value, FrozenModelConfig), "Frozen teacher/sampling services need a separate lifecycle contract"
    )
    if isinstance(value, BaseModel):
        for key in type(value).model_fields:
            item = getattr(value, key)
            if key == "judges":
                _need(not item, "Judge services need a separate lifecycle contract")
            _external_models(item, judge)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in {"judges", "custom_rm", "judge_model_path", "rm_server_url"}:
                _need(not item, "Judge services need a separate lifecycle contract")
            _external_models(item, judge)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _external_models(item, judge)


def _loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def resolve_plan(documents: dict[str, dict], run_dir: Path, *, recovery=None) -> tuple[dict, dict, dict]:
    """Resolve native configs and derive logical tasks; no files, processes or GPU discovery."""
    run_dir = _absolute(run_dir)
    classes = kinds({name + ".template.toml": b"" for name in documents}, KINDS)
    _need(
        set(documents) == set(classes),
        "Expected trainer, orchestrator, inference, deployment and optional judge configs",
    )
    documents = copy.deepcopy(documents)
    deployment = documents["deployment"]
    classes["deployment"] = deployment_class(deployment)
    colocated = deployment["type"] == "single_node"
    fields = {"type", "gpus_per_node", "num_train_gpus", "num_infer_gpus"} if colocated else DEPLOYMENT_FIELDS
    if colocated and "judge" in documents:
        fields.add("num_rm_gpus")
    _need(fields <= deployment.keys(), "Author every supported deployment field explicitly")
    _need(
        deployment.keys()
        <= fields
        | (
            {"observation_timeout_seconds"}
            if colocated
            else {"nodes_per_fsdp_group", "policy_replicas_per_node", "observation_timeout_seconds"}
        ),
        "Unsupported deployment field outside the separated-component subset",
    )
    counts = (
        (fields - {"type"})
        if colocated
        else {"num_train_nodes", "gpus_per_node", "num_infer_nodes", "num_infer_replicas"}
    )
    for field in counts:
        _need(
            type(deployment[field]) is int and deployment[field] > 0, f"deployment.{field} must be a positive integer"
        )
    _need(colocated or deployment["orchestrator_on_inference"] is True, "Place the orchestrator on the policy node")
    _need(
        deployment.get("nodes_per_fsdp_group") in (None, "None"),
        "Author trainer parallelism; FSDP auto-setup is unsupported",
    )
    _need(
        colocated or deployment["num_infer_nodes"] == 1,
        "Each TP1/DP1 policy replica occupies one host",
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
    if "judge" in documents:
        _need("output_dir" not in documents["judge"], "Set judge output through the preparation directory")
        submitted["judge"] = {**documents["judge"], "output_dir": str(run_dir / "judge")}
    configs = {name: cls.model_validate(copy.deepcopy(submitted[name])) for name, cls in classes.items()}
    train, orch, infer, deploy = (configs[name] for name in KINDS)
    _need(
        infer.slurm is None and not infer.dry_run and infer.deployment.type == "single_node",
        "Inference must run locally without Slurm submission or dry-run",
    )
    _need(
        len({c.weight_broadcast.type for c in (train, orch, infer)}) == 1,
        "Component execution requires the same authored weight transport",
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
    trainer_nodes = 1 if colocated else deploy.num_train_nodes
    replicas = deploy.num_infer_gpus if colocated else deploy.num_infer_replicas
    if train.weight_broadcast.type == "nccl":
        _need(
            train.max_steps is not None and train.max_steps >= 3,
            "Prepared NCCL needs at least three updates for a reachable trained transfer; completion still requires observed post-update requests",
        )
        _need(
            train.native_bf16 is not None and train.native_bf16 == infer.native_bf16,
            "Prepared NCCL requires the matched explicit native BF16 profile",
        )
        _need(
            not train.weight_broadcast.quantize_in_weight_transfer
            and train.weight_broadcast.inference_world_size == replicas,
            "Prepared NCCL requires unquantized transfer and the exact policy receiver count",
        )
        _need(
            train.weight_broadcast.host == orch.weight_broadcast.host
            and not _loopback(train.weight_broadcast.host)
            and train.weight_broadcast.host not in {"0.0.0.0", "::"},
            "Prepared NCCL requires the same explicit trainer-zero rendezvous host",
        )
    _need(
        client.request_drain_replicas == replicas,
        "Author matching client.request_drain_replicas and deployment.num_infer_replicas",
    )
    per_node = replicas if colocated else deploy.policy_replicas_per_node
    _need(
        type(deployment.get("policy_replicas_per_node", 1)) is int and per_node <= deploy.gpus_per_node,
        "policy_replicas_per_node must fit the assigned GPUs",
    )
    _need(len(client.base_url) == replicas, "Author one endpoint for every policy replica")
    policies = []
    for index, url in enumerate(client.base_url):
        gpu = deploy.num_train_gpus + index if colocated else index % per_node
        port = infer.server.port + (index if colocated else gpu)
        _need(port <= 65535, "Policy replica port exceeds 65535")
        endpoint(url, port, loopback=colocated or replicas == 1)
        policies.append(
            {
                "name": "inference" if replicas == 1 and not colocated else f"inference-{index}",
                "task": 0 if colocated else trainer_nodes + index // per_node,
                "gpu": gpu,
                "endpoint": url,
                "port": port,
            }
        )
    policy_nodes = (replicas + per_node - 1) // per_node
    _need(
        all(_loopback(urlsplit(url).hostname) for url in client.base_url)
        or infer.server.host in (None, "0.0.0.0", "::"),
        "Remote policy replicas require a wildcard inference listen host",
    )
    for task in sorted({p["task"] for p in policies}):
        hosts = {urlsplit(p["endpoint"]).hostname for p in policies if p["task"] == task}
        _need(len(hosts) == 1, "Replicas on one task must use the same explicit host")
        if not colocated and task != trainer_nodes:
            _need(
                not any(_loopback(host) for host in hosts), "Remote policy endpoints must use assigned host addresses"
            )
    _need(len(set(client.base_url)) == replicas, "Policy endpoints must be unique")
    policy_hosts = {p["task"]: urlsplit(p["endpoint"]).hostname for p in policies}
    _need(len(set(policy_hosts.values())) == policy_nodes, "Policy hosts must differ across tasks")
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
    world_size = deploy.num_train_gpus if colocated else trainer_nodes * deploy.gpus_per_node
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
    judge_plan = None
    if "judge" in configs:
        judge = configs["judge"]
        _need(
            judge.slurm is None
            and not judge.dry_run
            and judge.deployment.type == "single_node"
            and judge.api_server_count == 1
            and judge.native_bf16 is None
            and judge.weight_update_consistency == "async"
            and judge.weight_broadcast.type == "filesystem",
            "Judge must be one local frozen async inference service without policy controls",
        )
        _need(judge.parallel.tp * judge.parallel.dp <= deploy.gpus_per_node, "Judge parallelism exceeds assigned GPUs")
        _need(
            judge.server.host in (None, "0.0.0.0", "::") or (colocated and _loopback(judge.server.host)),
            "Judge must listen on its assigned host",
        )
        if colocated:
            _need(
                deploy.num_rm_gpus == judge.parallel.tp * judge.parallel.dp, "num_rm_gpus must equal judge TP times DP"
            )
        _need(
            judge.vllm_extra.get("load_format") != "dummy" and not judge.vllm_extra,
            "Judge vllm_extra overrides are unsupported; use native fields",
        )
        judge_model = str(_absolute(judge.model.name))
        _need(judge_model == judge.model.name, "Author the canonical judge model name without path normalization")
        _need(
            type(documents["judge"].get("model", {}).get("max_model_len")) is int
            and documents["judge"].get("model", {}).get("dtype") in ("bfloat16", "float16", "float32"),
            "Author judge model.max_model_len and model.dtype explicitly",
        )
        args = [env.args for env in orch.train.env if env.id == "rubric-judge-env"]
        _need(bool(args), "Managed judge needs a rubric-judge-env consumer")
        judge_url = args[0].get("rm_server_url")
        endpoint(judge_url, judge.server.port, loopback=colocated, path="")
        _need(
            colocated or urlsplit(judge_url).hostname not in policy_hosts.values(),
            "Judge and policy tasks must use different hosts",
        )
        _need(
            colocated or not _loopback(urlsplit(judge_url).hostname),
            "Judge endpoint must address the assigned judge host",
        )
        judge_plan = {
            "task": 0 if colocated else trainer_nodes + policy_nodes,
            "endpoint": judge_url,
            "model": judge_model,
            "gpus": judge.parallel.tp * judge.parallel.dp,
        }
        judge_references(orch.model_dump(), judge_model, judge_url)
    _external_models(orch, judge_plan)
    effective = {name: to_toml_dict(config) for name, config in configs.items()}
    for name, cls in classes.items():
        _authored(submitted[name], effective[name], name)
        reloaded = cls.model_validate(tomllib.loads(_bytes(effective[name]).decode()))
        _need(
            reloaded.model_dump() == configs[name].model_dump(),
            f"Native effective config changed on TOML reload: {name}",
        )
    plan = {
        "trainer_nodes": trainer_nodes,
        "gpus_per_node": deploy.gpus_per_node,
        "nodes": 1 if colocated else trainer_nodes + policy_nodes + int(judge_plan is not None),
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
            for index in range(trainer_nodes)
        ]
        + [{"task": trainer_nodes, "role": "policy_orchestrator", "trainer_ranks": []}],
    }
    if train.weight_broadcast.type == "nccl":
        plan["nccl"] = train.weight_broadcast.model_dump()
    if "observation_timeout_seconds" in deployment:
        plan["observation_timeout_seconds"] = deploy.observation_timeout_seconds
    if replicas > 1 or colocated:
        plan["policies"] = policies
        plan["tasks"] += [
            {"task": task, "role": "policy", "trainer_ranks": []}
            for task in range(trainer_nodes + 1, trainer_nodes + policy_nodes)
        ]
    if judge_plan is not None:
        plan["judge"] = judge_plan
        plan["tasks"].append({"task": judge_plan["task"], "role": "judge", "trainer_ranks": []})
    if colocated:
        slots = {
            "trainer": list(range(world_size)),
            **{row["name"]: [row["gpu"]] for row in policies},
            "orchestrator": [],
        }
        if judge_plan is not None:
            first = world_size + replicas
            slots["judge"] = list(range(first, first + judge_plan["gpus"]))
        plan.update(
            layout="single_node",
            coordinator_task=0,
            tasks=[
                {"task": 0, "role": "colocated", "trainer_ranks": list(range(world_size)), "component_devices": slots}
            ],
        )
        reserved_ports(plan, configs)
    if recovery is not None:
        from prime_rl.utils.recovery_plan import validate_recovery

        plan["recovery"] = validate_recovery(recovery, configs, effective, plan)
    return submitted, effective, plan


def _bind_sources(files):
    values = json.loads(files["bindings.json"], object_pairs_hook=_unique_object)
    _need(
        isinstance(values, dict) and all(isinstance(v, str) for v in values.values()),
        "Bindings must be JSON string values",
    )
    documents, used = {}, set()
    for name in kinds(files, KINDS):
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
    base_names = {"bindings.json"} | {
        name + suffix for name in KINDS for suffix in (".template.toml", ".toml", ".effective.toml")
    }
    _need(
        isinstance(handoff["files"], dict) and set(files) == set(handoff["files"]) and base_names <= files.keys(),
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
    recovery = (
        json.loads(files["recovery.json"], object_pairs_hook=_unique_object) if "recovery.json" in files else None
    )
    submitted, effective, plan = resolve_plan(documents, run_dir, recovery=recovery)
    replicas = replica_configs(submitted, plan)
    names = {"bindings.json"} | {
        name + suffix for name in kinds(files, KINDS) for suffix in (".template.toml", ".toml", ".effective.toml")
    }
    names.update(replicas)
    if recovery is not None:
        names.add("recovery.json")
    if "parent.json" in files:
        names.add("parent.json")
        if "judge.template.toml" in files:
            names.add("judge-parent.json")
    _need(not require_parent or "parent.json" in files, "Prepare again with --pin-parent before execution")
    _need(
        set(files) == names and isinstance(handoff["files"], dict) and set(handoff["files"]) == names,
        "Prepared component file set differs from the schema-2 contract",
    )
    _need(
        handoff["bound_names"] == used
        and json.dumps(handoff["plan"], sort_keys=True, allow_nan=False) == json.dumps(plan, sort_keys=True),
        "Component plan differs from native resolution",
    )
    for name in kinds(files, KINDS):
        _need(
            files[name + ".toml"] == _bytes(submitted[name])
            and files[name + ".effective.toml"] == _bytes(effective[name]),
            f"Resolved component bytes differ: {name}",
        )
    for name, expected in replicas.items():
        _need(files[name] == expected, f"Resolved replica bytes differ: {name}")
    if "parent.json" in files:
        _parent(json.loads(files["parent.json"], object_pairs_hook=_unique_object), plan["parent_directory"])
    if "judge-parent.json" in files:
        _parent(json.loads(files["judge-parent.json"], object_pairs_hook=_unique_object), plan["judge"]["model"])
    return plan


def prepare_plan(
    trainer, orchestrator, inference, deployment, bindings, output, *, pin_parent=False, judge=None, recovery=None
):
    """Write a schema-2 config bundle; optional parent inventory reads only local files."""
    output = Path(os.path.abspath(output))
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Preparation output must be new: {output}")
    files = {
        name + ".template.toml": path.read_bytes()
        for name, path in zip(KINDS, (trainer, orchestrator, inference, deployment), strict=True)
    }
    if judge is not None:
        files["judge.template.toml"] = judge.read_bytes()
    files["bindings.json"] = bindings.read_bytes()
    documents, used = _bind_sources(files)
    recovery_document = None
    if recovery is not None:
        from prime_rl.utils.checkpoint_recovery import prepare_document

        _need(pin_parent, "Recovery requires --pin-parent")
        _need(output == output.resolve(), "Recovery output must use a canonical path")
        recovery_document = prepare_document(recovery)
        files["recovery.json"] = (json.dumps(recovery_document, sort_keys=True, indent=2) + "\n").encode()
    submitted, effective, plan = resolve_plan(documents, output / "run", recovery=recovery_document)
    values = json.loads(files["bindings.json"], object_pairs_hook=_unique_object)
    files["bindings.json"] = (json.dumps(values, sort_keys=True, indent=2) + "\n").encode()
    for name in kinds(files, KINDS):
        files[name + ".toml"], files[name + ".effective.toml"] = _bytes(submitted[name]), _bytes(effective[name])
    files.update(replica_configs(submitted, plan))
    if pin_parent:
        from prime_rl.orchestrator.train_source import validate_exclude_tasks
        from prime_rl.utils.rl_observation import checkpoint_manifest
        from prime_rl.utils.run_prepared import inventory

        exclude_tasks = effective["orchestrator"].get("exclude_tasks_path")
        if exclude_tasks not in (None, "None"):
            validate_exclude_tasks(Path(exclude_tasks))
        parent_path = Path(plan["parent_directory"])
        _need(
            parent_path == parent_path.resolve(),
            "--pin-parent requires a canonical parent path; bind its resolved path",
        )
        checkpoint_manifest(parent_path)
        parent = inventory(parent_path)
        files["parent.json"] = (json.dumps(parent, sort_keys=True, indent=2) + "\n").encode()
        if judge is not None:
            judge_path = Path(plan["judge"]["model"])
            _need(judge_path == judge_path.resolve(), "Bind the canonical judge model path")
            checkpoint_manifest(judge_path)
            files["judge-parent.json"] = (json.dumps(inventory(judge_path), sort_keys=True, indent=2) + "\n").encode()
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
