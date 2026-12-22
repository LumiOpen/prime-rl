"""Explicit policy replicas and one frozen rubric judge for native component runs."""

from urllib.parse import urlsplit

from pydantic import Field

from prime_rl.configs.rl import MultiNodeDeploymentConfig, SingleNodeDeploymentConfig


class ComponentDeploymentConfig(MultiNodeDeploymentConfig):
    policy_replicas_per_node: int = Field(1, ge=1)
    """TP1/DP1 policy processes per inference host, each assigned one GPU."""

    observation_timeout_seconds: float = Field(30.0, gt=0, allow_inf_nan=False)
    """Site budget for final post-stop journal verification, independent of training science."""

    @property
    def total_infer_nodes(self) -> int:
        return (self.num_infer_replicas + self.policy_replicas_per_node - 1) // self.policy_replicas_per_node


class SingleNodeComponentDeploymentConfig(SingleNodeDeploymentConfig):
    gpus_per_node: int = Field(8, gt=0, strict=True)
    num_train_gpus: int = Field(1, gt=0, strict=True)
    num_infer_gpus: int = Field(1, gt=0, strict=True)
    num_rm_gpus: int | None = Field(None, gt=0, strict=True)

    observation_timeout_seconds: float = Field(30.0, gt=0, allow_inf_nan=False)
    """Site budget for final post-stop journal verification."""


def deployment_class(document):
    from prime_rl.utils.component_plan import _need

    classes = {"multi_node": ComponentDeploymentConfig, "single_node": SingleNodeComponentDeploymentConfig}
    _need(document.get("type") in classes, "Author component deployment.type as single_node or multi_node")
    return classes[document["type"]]


def single_node(plan):
    from prime_rl.utils.component_plan import _need

    if "layout" in plan:
        _need(plan["layout"] == "single_node", "Unknown native component layout")
        return True
    _need(
        "coordinator_task" not in plan and all("component_devices" not in row for row in plan.get("tasks", [])),
        "Single-node component fields require an explicit single_node layout",
    )
    return False


def coordinator_task(plan):
    return plan["coordinator_task"] if single_node(plan) else plan["trainer_nodes"]


def trainer_tasks(plan):
    return [row["task"] for row in plan["tasks"] if row["trainer_ranks"]]


def service_tasks(plan):
    tasks = {row["task"] for row in policy_services(plan)}
    if "judge" in plan:
        tasks.add(plan["judge"]["task"])
    return sorted(tasks)


def trainer_rank_tasks(plan):
    from prime_rl.utils.component_plan import _need

    pairs = [(rank, row["task"]) for row in plan["tasks"] for rank in row["trainer_ranks"]]
    _need([rank for rank, _ in pairs] == list(range(plan["trainer_world_size"])), "Trainer rank roster differs")
    return dict(pairs)


def recovery_topology(plan):
    if not single_node(plan):
        return None
    return {
        "layout": plan["layout"],
        "coordinator_task": coordinator_task(plan),
        "nodes": plan["nodes"],
        "trainer_nodes": plan["trainer_nodes"],
        "gpus_per_node": plan["gpus_per_node"],
        "trainer_world_size": plan["trainer_world_size"],
        "tasks": plan["tasks"],
        "policies": [{key: row[key] for key in ("name", "task", "gpu")} for row in policy_services(plan)],
        "judge": {key: plan["judge"][key] for key in ("task", "gpus")} if "judge" in plan else None,
    }


def reserved_ports(plan, configs):
    """Explicit single-host listeners, including conservatively reserved DP RPC ports."""
    from prime_rl.utils.component_plan import _need

    if not single_node(plan):
        return {}
    ports = {}
    base = configs["inference"].data_parallel_rpc_port
    for index, policy in enumerate(policy_services(plan)):
        ports[policy["name"] + ".http"] = policy["port"]
        ports[policy["name"] + ".rpc"] = base + index
    if "judge" in plan:
        ports.update({"judge.http": configs["judge"].server.port, "judge.rpc": configs["judge"].data_parallel_rpc_port})
    if "nccl" in plan:
        ports["weight_broadcast"] = plan["nccl"]["port"]
    _need(
        all(type(port) is int and 1024 <= port <= 65535 for port in ports.values()),
        "Component ports must be in 1024..65535",
    )
    _need(len(set(ports.values())) == len(ports), f"Single-node component ports overlap: {ports}")
    return ports


def kinds(files, base):
    from prime_rl.configs.inference import InferenceConfig

    return {**base, **({"judge": InferenceConfig} if "judge.template.toml" in files else {})}


def endpoint(value, port, *, loopback=False, path="/v1"):
    from prime_rl.utils.component_plan import _loopback, _need

    _need(
        isinstance(value, str) and all(32 < ord(c) < 127 for c in value),
        "Service URL contains whitespace or control characters",
    )
    parsed = urlsplit(value)
    _need(
        parsed.scheme == "http"
        and bool(parsed.hostname)
        and parsed.port == port
        and parsed.path == path
        and not parsed.query
        and not parsed.fragment
        and parsed.username is None
        and parsed.password is None
        and (not loopback or _loopback(parsed.hostname)),
        "Service endpoint must be a direct loopback HTTP URL at its configured port"
        if loopback
        else "Service endpoint must be a direct HTTP URL at its configured port",
    )
    return parsed


def policy_services(plan):
    if single_node(plan):
        from prime_rl.utils.component_plan import _need

        _need(
            isinstance(plan.get("policies"), list) and bool(plan["policies"]), "Single-node policy roster is required"
        )
        return plan["policies"]
    return plan.get(
        "policies",
        [
            {
                "name": "inference",
                "task": plan["trainer_nodes"],
                "gpu": 0,
                "endpoint": plan["policy_endpoint"],
                "port": urlsplit(plan["policy_endpoint"]).port,
            }
        ],
    )


def selected_devices(plan, task, assigned):
    if single_node(plan):
        from prime_rl.utils.component_plan import _need

        slots = plan["tasks"][task]["component_devices"]
        used = [index for indices in slots.values() for index in indices]
        _need(
            all(type(index) is int and 0 <= index < len(assigned) for index in used) and len(set(used)) == len(used),
            "Component GPU slots must be disjoint and within the assigned device list",
        )
        return {name: [assigned[index] for index in indices] for name, indices in slots.items()}
    if task < plan["trainer_nodes"]:
        return {"trainer": assigned}
    selected = {p["name"]: [assigned[p["gpu"]]] for p in policy_services(plan) if p["task"] == task}
    if task == plan["trainer_nodes"]:
        selected["orchestrator"] = []
    if plan.get("judge", {}).get("task") == task:
        selected["judge"] = assigned[: plan["judge"]["gpus"]]
    return selected


def service_component(name):
    return "inference" if name.startswith("inference") else name


def replica_configs(submitted, plan):
    """Materialize and validate the complete per-process inference configs."""
    import copy
    import tomllib
    from pathlib import Path

    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.utils.component_plan import _authored, _need
    from prime_rl.utils.config import to_toml_dict
    from prime_rl.utils.prepare_components import _bytes

    files = {}
    for policy in plan.get("policies", []):
        name = policy["name"]
        document = copy.deepcopy(submitted["inference"])
        document.setdefault("server", {})["port"] = policy["port"]
        if single_node(plan):
            base = InferenceConfig.model_validate(copy.deepcopy(submitted["inference"])).data_parallel_rpc_port
            document["data_parallel_rpc_port"] = base + int(name.removeprefix("inference-"))
        document["output_dir"] = str(Path(document["output_dir"]).parent / name)
        config = InferenceConfig.model_validate(copy.deepcopy(document))
        effective = to_toml_dict(config)
        _authored(document, effective, name)
        _need(
            InferenceConfig.model_validate(tomllib.loads(_bytes(effective).decode())).model_dump()
            == config.model_dump(),
            "Replica effective config changed on reload",
        )
        files[name + ".toml"] = _bytes(document)
        files[name + ".effective.toml"] = _bytes(effective)
    return files


def is_service(name):
    return name == "judge" or name.startswith("inference")


def judge_references(value, model, url):
    """Only the retained rubric-judge custom_rm contract may use this managed judge."""
    from prime_rl.utils.component_plan import _need

    if isinstance(value, dict):
        if value.get("id") == "rubric-judge-env":
            args = value.get("args", {})
            _need(
                args.get("custom_rm") is True
                and args.get("judge_model_path") == model
                and args.get("rm_server_url") == url,
                "Every rubric judge must bind the managed judge model and URL",
            )
            return 1
        return sum(judge_references(item, model, url) for item in value.values())
    if isinstance(value, list):
        return sum(judge_references(item, model, url) for item in value)
    return 0
