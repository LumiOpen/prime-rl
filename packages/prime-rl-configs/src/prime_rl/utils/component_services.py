"""Explicit policy replicas and one frozen rubric judge for native component runs."""

from urllib.parse import urlsplit

from pydantic import Field

from prime_rl.configs.rl import MultiNodeDeploymentConfig


class ComponentDeploymentConfig(MultiNodeDeploymentConfig):
    policy_replicas_per_node: int = Field(1, ge=1)
    """TP1/DP1 policy processes per inference host, each assigned one GPU."""

    observation_timeout_seconds: float = Field(30.0, gt=0, allow_inf_nan=False)
    """Site budget for final post-stop journal verification, independent of training science."""

    @property
    def total_infer_nodes(self) -> int:
        return (self.num_infer_replicas + self.policy_replicas_per_node - 1) // self.policy_replicas_per_node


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
