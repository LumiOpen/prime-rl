"""Prepare a fresh combined native RL configuration with separate site settings."""
from __future__ import annotations

import argparse
import copy
import inspect
import json
import tomllib
from importlib.metadata import version
from pathlib import Path

from prime_rl.configs.rl import RLConfig
from prime_rl.utils.config import to_toml_dict
from prime_rl.utils.prepare_components import _bytes, _sha, _unique_object, bind

# These are native config fields, not a second launcher or configuration language.
SITE_FIELDS = {
    "deployment", "slurm", "env_vars", "trainer.env_vars", "orchestrator.env_vars",
    "inference.env_vars", "inference.parallel", "inference.server", "inference.deployment",
    "inference.data_parallel_rpc_port", "orchestrator.model.client.base_url",
}


def _leaves(value, prefix=""):
    if isinstance(value, dict) and value:
        for key, item in value.items():
            yield from _leaves(item, f"{prefix}.{key}" if prefix else key)
    else:
        yield prefix, value


def _check_explicit(expected, actual, path="config"):
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key, value in expected.items():
            if key not in actual:
                raise ValueError(f"Native resolution removed explicit field: {path}.{key}")
            _check_explicit(value, actual[key], f"{path}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            _check_explicit(left, right, f"{path}[{index}]")
    elif expected != actual:
        raise ValueError(f"Native setup rewrites {path}; inspect authored and resolved settings and remove the conflict")


def merge_site(science: dict, site: dict) -> dict:
    """Site fields may be supplied once; they cannot override authored science."""
    if "inference" in site and not isinstance(science.get("inference"), dict):
        raise ValueError("Declare an inference table in science before adding managed inference site settings")
    for path, _ in _leaves(site):
        if path and not any(path == key or path.startswith(key + ".") for key in SITE_FIELDS):
            raise ValueError(f"Not a site field: {path}; put scientific settings in the RL config")
    result = copy.deepcopy(science)

    def merge(target, extra, prefix=""):
        for key, value in extra.items():
            path = f"{prefix}.{key}" if prefix else key
            if key in target:
                if isinstance(target[key], dict) and isinstance(value, dict):
                    merge(target[key], value, path)
                else:
                    raise ValueError(f"Set {path} in one place; site overrides are not supported")
            else:
                target[key] = copy.deepcopy(value)

    merge(result, site)
    return result


def resolve(document: dict, run_dir: Path) -> tuple[dict, dict]:
    """Resolve native defaults, rejecting explicit values that native setup changes."""
    for path, value in _leaves(document):
        if path.split(".")[-1] == "output_dir" or (path.endswith("resume_step") and value not in (None, "None")):
            raise ValueError(f"{path}: this prepares a fresh run; use native recovery for existing state")
    if document.get("clean_output_dir"):
        raise ValueError("Fresh preparation never cleans existing outputs")
    submitted = copy.deepcopy(document)
    submitted["output_dir"] = str(run_dir)
    config = RLConfig.model_validate(copy.deepcopy(submitted))
    effective = to_toml_dict(config)
    _check_explicit(submitted, effective)
    reloaded = RLConfig.model_validate(tomllib.loads(_bytes(effective).decode()))
    if reloaded.model_dump() != config.model_dump():
        raise ValueError("Native effective config changed on TOML reload")
    return submitted, effective


def prepare(config: Path, bindings: Path, site: Path, output: Path, *, pin_parent: bool = False) -> dict:
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Preparation output must be new: {output}")
    sources = {"rl.template.toml": config.read_bytes(), "site.toml": site.read_bytes()}
    values = json.loads(bindings.read_bytes(), object_pairs_hook=_unique_object)
    if not isinstance(values, dict) or any(not isinstance(v, str) for v in values.values()):
        raise ValueError("Bindings must be a JSON object of string values")
    science, science_used = bind(tomllib.loads(sources["rl.template.toml"].decode()), values)
    location, site_used = bind(tomllib.loads(sources["site.toml"].decode()), values)
    if unused := sorted(values.keys() - science_used - site_used):
        raise ValueError(f"Unused bindings (check spelling or selected recipe): {unused}")
    submitted, effective = resolve(merge_site(science, location), output / "run")
    files = {**sources, "bindings.json": (json.dumps(values, sort_keys=True, indent=2) + "\n").encode(),
             "rl.toml": _bytes(submitted), "rl.effective.toml": _bytes(effective)}
    if pin_parent:
        from prime_rl.utils.rl_observation import checkpoint_manifest
        from prime_rl.utils.run_prepared import inventory

        components = [effective.get(name) for name in ("trainer", "inference", "orchestrator")]
        if not all(isinstance(component, dict) for component in components):
            raise ValueError("--pin-parent requires managed trainer, inference and orchestrator configurations")
        parents = [Path(component["model"]["name"]).resolve() for component in components]
        if not all(parent == parents[0] and parent.is_dir() for parent in parents):
            raise ValueError("--pin-parent requires the same local parent for trainer, inference and orchestrator")
        checkpoint_manifest(parents[0])
        files["parent.json"] = (json.dumps(inventory(parents[0]), sort_keys=True, indent=2) + "\n").encode()
    report = {"schema_version": 1, "status": "native_combined_config_validated", "scope": "configuration_only",
              "run_dir": str(output / "run"), "bound_names": sorted(science_used | site_used),
              "producer": {"module_sha256": _sha(Path(__file__).read_bytes()),
                           "source_modules": {obj.__module__: _sha(Path(inspect.getfile(obj)).read_bytes())
                                              for obj in (bind, to_toml_dict, RLConfig)},
                           "packages": {name: version(name) for name in
                                        ("prime-rl-configs", "prime-pydantic-config", "pydantic")}},
              "files": {name: _sha(data) for name, data in files.items()},
              "completion_marker": "handoff.json",
              "relocatable": False,
              "deployment": effective["deployment"], "weight_broadcast": effective["weight_broadcast"],
              "pending": ["model, tokenizer, dataset and reward-resource identities",
                          "container, devices, framework numerics and site qualification",
                          "launch-time config and fresh-output verification",
                          "site environment variables may change numerics; qualify them with the full runtime",
                          "full native source and transitive dependency closure; module pins alone are incomplete"]}
    output.mkdir(parents=True, mode=0o700)
    for name, data in files.items():
        (output / name).write_bytes(data)
    (output / "handoff.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "bindings", "site", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--pin-parent", action="store_true", help="Pin the local parent bytes for a prepared run")
    args = parser.parse_args()
    try:
        result = prepare(args.config, args.bindings, args.site, args.output, pin_parent=args.pin_parent)
    except (OSError, ValueError, AssertionError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
