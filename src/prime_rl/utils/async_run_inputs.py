"""Recipe binding and runtime identity for bounded native async runs."""

import copy
import re
import shutil
import sys
import tomllib
from pathlib import Path

from prime_rl.utils import async_checkpoint_lifecycle as lifecycle
from prime_rl.utils import async_checkpoint_resume as resume
from prime_rl.utils.async_run_snapshot import pythonpath
from prime_rl.utils.checkpoint_observation import need, pin

ROLES = ("trainer", "orchestrator", "policy-0", "policy-1")
PACKAGES = ("torch", "vllm", "transformers", "triton", "flash-attn")
DEVICE_KEYS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")


def tree_pin(root):
    root = Path(root)
    need(
        root.is_absolute() and root.is_dir() and not root.is_symlink(), f"Use an absolute local input directory: {root}"
    )
    paths = sorted(root.rglob("*"))
    need(all(not path.is_symlink() for path in paths), f"Input snapshot contains links: {root}")
    files = {str(path.relative_to(root)): pin(path) for path in paths if path.is_file()}
    need(files, f"Empty input snapshot: {root}")
    return files


def bind(value, paths):
    if isinstance(value, dict):
        return {key: bind(child, paths) for key, child in value.items()}
    if isinstance(value, list):
        return [bind(child, paths) for child in value]
    if isinstance(value, str):
        match = re.fullmatch(r"\$\{([A-Z_][A-Z_0-9]*)\}", value)
        if match:
            need(match[1] in paths, f"Missing path binding: {match[1]}")
            return paths[match[1]]
        need("${" not in value, "Bindings must replace a whole TOML value")
    return value


def validate_bindings(bindings):
    need(bindings["schema"] == "prime-rl-stock-async-bindings-v1", "Wrong bindings schema")
    need(set(bindings) == {"schema", "paths", "runtime", "execution"}, "Unknown or missing bindings section")
    need(
        set(bindings["paths"]) == {"POLICY_MODEL", "DATA_MATH_EN", "DATA_MATH_FI"}, "Bind the parent and both math arms"
    )
    need(
        all(type(path) is str and Path(path).is_absolute() for path in bindings["paths"].values()),
        "Input paths must be absolute",
    )
    runtime = bindings["runtime"]
    need(set(runtime) == {"python", "pythonpath", "files"}, "Runtime requires python, pythonpath and files")
    need(Path(runtime["python"]).is_absolute(), "Runtime Python must be absolute")
    for name in ("files", "pythonpath"):
        paths = runtime[name]
        need(type(paths) is list and len(paths) == len(set(paths)), f"Distinct runtime {name} required")
        need(all(type(path) is str and Path(path).is_absolute() for path in paths), f"Absolute runtime {name} required")
    need(runtime["files"], "Pin at least one runtime image or dependency artifact")
    execution = bindings["execution"]
    need(
        set(execution)
        == {
            "site",
            "backend",
            "visible_devices",
            "devices",
            "ports",
            "environment",
            "timeout_seconds",
            "observation_timeout_seconds",
        },
        "Unknown or missing execution setting",
    )
    need(type(execution["site"]) is str and execution["site"], "Name the execution site")
    need(execution["backend"] in ("rocm", "cuda"), "Choose rocm or cuda device mapping")
    visible = execution["visible_devices"]
    need(
        type(visible) is list and visible and len(visible) == len(set(visible)),
        "Declare distinct allocation device selectors",
    )
    need(
        all(type(value) is str and re.fullmatch(r"(?:[0-9]+|GPU-[A-Za-z0-9-]+)", value) for value in visible),
        "Invalid allocation device selector",
    )
    groups = execution["devices"]
    need(set(groups) == {"trainer", "policy-0", "policy-1"}, "Place trainer and both policy servers")
    slots = []
    for role, count in (("trainer", 4), ("policy-0", 1), ("policy-1", 1)):
        group = groups[role]
        need(type(group) is list and len(group) == count, f"Expected {count} device slots for {role}")
        need(
            all(type(slot) is int and 0 <= slot < len(visible) for slot in group),
            "Device slot is outside declared allocation",
        )
        slots.extend(group)
    need(len(slots) == len(set(slots)), "Trainer and policy device slots overlap")
    ports = execution["ports"]
    need(set(ports) == {"policy", "rpc", "broadcast"}, "Declare policy, RPC and broadcast ports")
    need(
        all(type(ports[key]) is list and len(ports[key]) == 2 for key in ("policy", "rpc")),
        "Two policy and RPC ports required",
    )
    values = [*ports["policy"], *ports["rpc"], ports["broadcast"]]
    need(
        all(type(port) is int and 1024 <= port <= 65535 for port in values) and len(set(values)) == len(values),
        "Distinct unprivileged role ports required",
    )
    for key, value in execution["environment"].items():
        need(type(key) is str and type(value) is str, "Execution environment values must be strings")
        need(re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key), "Invalid environment variable name")
        need(
            key not in {*DEVICE_KEYS, "PYTHONPATH", "PATH", "PYTHONHOME", "LD_PRELOAD"}
            and not key.startswith("PRIME_RL_"),
            "Execution environment cannot replace source, placement or diagnostic controls",
        )
    for key, maximum in (("timeout_seconds", 14400), ("observation_timeout_seconds", 1800)):
        need(type(execution[key]) is int and 0 < execution[key] <= maximum, f"Invalid bounded {key}")


def role_environments(bindings, native, inherited):
    validate_bindings(bindings)
    need(
        not any(
            key.startswith(
                ("PRIME_RL_NATIVE_BF16_", "PRIME_RL_PARITY_", "PRIME_RL_EXACT_", "PRIME_RL_CHECKPOINT_OBSERVATION_")
            )
            for key in inherited
        ),
        "Remove inherited diagnostic controls",
    )
    execution = bindings["execution"]
    parent = {
        **inherited,
        **execution["environment"],
        "PYTHONPATH": pythonpath(native, bindings["runtime"]["pythonpath"]),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    result = {"orchestrator": lifecycle.cpu_environment(parent)}
    for role, slots in execution["devices"].items():
        physical = ",".join(execution["visible_devices"][slot] for slot in slots)
        logical = ",".join(str(index) for index in range(len(slots)))
        values = {key: logical for key in DEVICE_KEYS}
        values["ROCR_VISIBLE_DEVICES" if execution["backend"] == "rocm" else "CUDA_VISIBLE_DEVICES"] = physical
        result[role] = {**parent, **values}
    return result


def validate_allocation(bindings, inherited):
    """Bind allocation-local slots before the controller hides its own devices."""
    validate_bindings(bindings)
    execution = bindings["execution"]
    key = "ROCR_VISIBLE_DEVICES" if execution["backend"] == "rocm" else "CUDA_VISIBLE_DEVICES"
    need(
        inherited.get(key) == ",".join(execution["visible_devices"]),
        f"Run allocation {key} differs from declared visible_devices",
    )
    if execution["backend"] == "rocm":
        logical = ",".join(str(index) for index in range(len(execution["visible_devices"])))
        for alias in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
            need(
                alias not in inherited or inherited[alias] == logical, f"Conflicting inherited allocation mask: {alias}"
            )
    return {
        "backend": execution["backend"],
        "visible_devices": execution["visible_devices"],
        "devices": execution["devices"],
        "inherited_device_environment": {name: inherited[name] for name in DEVICE_KEYS if name in inherited},
    }


def capture_runtime(bindings):
    declared = bindings["runtime"]
    need(
        Path(sys.executable).resolve() == Path(declared["python"]).resolve(),
        "Prepare inside the selected runtime Python",
    )
    uv = shutil.which("uv")
    need(uv is not None, "uv must be available to native child processes")
    runtime = {
        "python": declared["python"],
        "pythonpath": declared["pythonpath"],
        "files": {path: pin(Path(path)) for path in declared["files"]},
        "packages": {name: lifecycle.package_version(name) for name in PACKAGES},
    }
    resume.verify_runtime({"runtime": runtime})
    return {
        **runtime,
        "python_file": pin(Path(sys.executable).resolve()),
        "uv": {"path": str(Path(uv).resolve()), "pin": pin(Path(uv).resolve())},
    }


def verify_runtime(runtime):
    packages = resume.verify_runtime({"runtime": runtime})
    need(pin(Path(sys.executable).resolve()) == runtime["python_file"], "Runtime Python binary changed")
    uv = shutil.which("uv")
    need(
        uv is not None and str(Path(uv).resolve()) == runtime["uv"]["path"], "Child uv resolves to a different runtime"
    )
    need(pin(Path(uv).resolve()) == runtime["uv"]["pin"], "Runtime uv binary changed")
    return packages


def derive_configs(recipe_dir, recipe, bindings, output):
    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.configs.trainer import TrainerConfig

    validate_bindings(bindings)
    parsed = {}
    for role, cls in (("trainer", TrainerConfig), ("orchestrator", OrchestratorConfig), ("inference", InferenceConfig)):
        raw = bind(tomllib.loads((Path(recipe_dir) / recipe[role]).read_text()), bindings["paths"])
        parsed[role] = cls.model_validate(raw)
    before = {role: config.model_dump(mode="json") for role, config in parsed.items()}
    ports = bindings["execution"]["ports"]
    trainer_output = Path(output) / "output/trainer"
    derived = {}
    for role in ROLES:
        original = parsed["inference" if role.startswith("policy-") else role]
        raw = copy.deepcopy(original.model_dump(mode="json"))
        if role.startswith("policy-"):
            index = int(role[-1])
            raw["server"].update(host="127.0.0.1", port=ports["policy"][index])
            raw["data_parallel_rpc_port"] = ports["rpc"][index]
        else:
            raw["output_dir"] = str(trainer_output if role == "trainer" else trainer_output / "run_default")
            raw["weight_broadcast"]["port"] = ports["broadcast"]
            if role == "orchestrator":
                raw["model"]["client"]["base_url"] = [f"http://127.0.0.1:{port}/v1" for port in ports["policy"]]
                raw["log"]["level"] = "debug"
        derived[role] = type(original).model_validate(raw)
    resume.validate_baseline_configs(
        derived, {"parent_model": bindings["paths"]["POLICY_MODEL"], "assets": bindings["paths"].values()}
    )
    need(
        derived["trainer"].ckpt.keep_last is None or derived["trainer"].ckpt.keep_last >= 2,
        "Retain the interval checkpoint for recovery",
    )
    return before, derived


def template_checks(config, parent, parent_identity):
    import verifiers as vf
    from renderers.configs import DefaultRendererConfig
    from renderers.default import DefaultRenderer
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(parent, local_files_only=True)
    need(tokenizer.eos_token_id == parent_identity["eos_token_id"], "Parent EOS differs from recipe")
    need(
        tokenizer.convert_tokens_to_ids("</think>") == parent_identity["think_end_token_id"],
        "Parent thinking-end token differs",
    )
    renderer = DefaultRenderer(tokenizer, DefaultRendererConfig.model_validate(config.renderer.model_dump()))
    evidence = []
    for spec in config.train.env:
        environment = vf.load_environment(spec.id, **spec.args)
        dataset = environment.get_dataset()
        need(len(dataset) > 0, f"Empty environment: {spec.name}")
        row = dataset[0]
        prompt = renderer.render_ids(row["prompt"], add_generation_prompt=True)
        expected = tokenizer.apply_chat_template(
            row["prompt"], tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=True
        )
        need(prompt == expected, f"Native/default template mismatch: {spec.name}")
        need(0 < len(prompt) < config.seq_len, "Prompt leaves no generation space")
        module = sys.modules[spec.id.replace("-", "_")]
        evidence.append(
            {
                "environment": spec.name,
                "rows": len(dataset),
                "sample_index": 0,
                "prompt_tokens": len(prompt),
                "template_equal": True,
                "module": module.__file__,
                "module_pin": pin(Path(module.__file__)),
            }
        )
    return evidence
