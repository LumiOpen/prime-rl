"""Bind and validate independently launched RL components without launching them."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import tomllib
from importlib.metadata import version
from pathlib import Path

import tomli_w

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.utils.config import to_toml_dict
from prime_rl.utils.validation import (
    validate_shared_ckpt_config,
    validate_shared_output_dir,
    validate_shared_tokenizer,
    validate_shared_wandb_config,
)

PLACEHOLDER = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")


def bind(document: dict, values: dict[str, str]) -> tuple[dict, set[str]]:
    """Substitute complete string leaves; never interpret bindings as TOML or shell."""
    used = set()

    def visit(value):
        if isinstance(value, dict):
            if any("${" in key for key in value):
                raise ValueError("Placeholders are values, not TOML keys")
            return {key: visit(item) for key, item in value.items()}
        if isinstance(value, list):
            return [visit(item) for item in value]
        if not isinstance(value, str) or "${" not in value:
            return value
        match = PLACEHOLDER.fullmatch(value)
        if match is None:
            raise ValueError(f"Use a complete string placeholder, got {value!r}")
        name = match[1]
        replacement = values.get(name)
        if not isinstance(replacement, str) or not replacement.strip() or "${" in replacement:
            raise ValueError(f"Missing or unresolved binding: {name}")
        used.add(name)
        return replacement

    return visit(document), used


def resolve(trainer: dict, orchestrator: dict, run_dir: Path) -> tuple[dict, dict]:
    """Validate through the native component classes, preserving their transport."""
    trainer = copy.deepcopy(trainer)
    orchestrator = copy.deepcopy(orchestrator)
    if "output_dir" in trainer or "output_dir" in orchestrator:
        raise ValueError("Set output paths through the fresh preparation directory, not the templates")
    trainer["output_dir"] = str(run_dir)
    orchestrator["output_dir"] = str(run_dir / "run_default")
    train = TrainerConfig.model_validate(trainer)
    orch = OrchestratorConfig.model_validate(orchestrator)
    for name, left, right in (
        ("model", train.model.name, orch.model.name),
        ("max_steps", train.max_steps, orch.max_steps),
        ("seq_len", train.model.seq_len, orch.seq_len),
        ("weight_broadcast.type", train.weight_broadcast.type, orch.weight_broadcast.type),
    ):
        if left != right:
            raise ValueError(f"Component mismatch for {name}: trainer={left!r}, orchestrator={right!r}")
    if train.weight_broadcast.type == "nccl":
        # The trainer's listen host and the orchestrator's connect host may differ.
        for name in ("port", "timeout", "inference_world_size", "quantize_in_weight_transfer"):
            if getattr(train.weight_broadcast, name) != getattr(orch.weight_broadcast, name):
                raise ValueError(f"Component mismatch for weight_broadcast.{name}")
    for name, config in (("trainer", train), ("orchestrator", orch)):
        if config.ckpt is not None:
            if config.ckpt.resume_step not in (None, -1):
                raise ValueError(f"{name}: full-state resume needs an existing run; this prepares a fresh run")
            if getattr(config.ckpt, "output_dir", None) is not None:
                raise ValueError(
                    f"{name}: external checkpoint output may reuse prior state; use the fresh run directory"
                )
    validate_shared_ckpt_config(train, orch)
    validate_shared_output_dir(train, orch)
    validate_shared_tokenizer(train, orch)
    validate_shared_wandb_config(train, orch)
    # Explicitly resolved native defaults are retained alongside authored configs.
    resolved = [to_toml_dict(config) for config in (train, orch)]
    for config, document in zip((train, orch), resolved, strict=True):
        reloaded = type(config).model_validate(tomllib.loads(_bytes(document).decode()))
        if reloaded.model_dump() != config.model_dump():
            raise ValueError(f"Native effective config changed on TOML reload: {type(config).__name__}")
    return tuple(resolved)


def _bytes(document: dict) -> bytes:
    return tomli_w.dumps(document).encode()


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate binding: {key}")
        result[key] = value
    return result


def prepare(
    trainer: Path,
    orchestrator: Path,
    bindings: Path,
    output: Path,
    *,
    inference: Path | None = None,
    deployment: Path | None = None,
    pin_parent: bool = False,
    judge: Path | None = None,
    recovery: Path | None = None,
) -> dict:
    """Write native configs; read the local parent only with --pin-parent. Never launch."""
    if (inference is None) != (deployment is None):
        raise ValueError("Supply --inference and --deployment together")
    if inference is not None:
        from prime_rl.utils.component_plan import prepare_plan

        return prepare_plan(
            trainer,
            orchestrator,
            inference,
            deployment,
            bindings,
            output,
            pin_parent=pin_parent,
            judge=judge,
            recovery=recovery,
        )
    if judge is not None:
        raise ValueError("--judge requires --inference and --deployment")
    if recovery is not None:
        raise ValueError("--recovery requires the native separated NCCL preparation")
    if pin_parent:
        raise ValueError("--pin-parent requires --inference and --deployment")
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Preparation output must be new: {output}")
    sources = {"trainer.template.toml": trainer.read_bytes(), "orchestrator.template.toml": orchestrator.read_bytes()}
    values = json.loads(bindings.read_bytes(), object_pairs_hook=_unique_object)
    if not isinstance(values, dict) or any(not isinstance(value, str) for value in values.values()):
        raise ValueError("Bindings must be a JSON object of string values")
    bound_train, train_used = bind(tomllib.loads(sources["trainer.template.toml"].decode()), values)
    bound_orch, orch_used = bind(tomllib.loads(sources["orchestrator.template.toml"].decode()), values)
    unused = sorted(values.keys() - train_used - orch_used)
    if unused:
        raise ValueError(f"Unused bindings (check spelling or selected recipe): {unused}")
    run_dir = output / "run"
    resolved_train, resolved_orch = resolve(bound_train, bound_orch, run_dir)
    files = {
        **sources,
        "bindings.json": (json.dumps(values, sort_keys=True, indent=2) + "\n").encode(),
        "trainer.toml": _bytes({**bound_train, "output_dir": str(run_dir)}),
        "orchestrator.toml": _bytes({**bound_orch, "output_dir": str(run_dir / "run_default")}),
        "trainer.effective.toml": _bytes(resolved_train),
        "orchestrator.effective.toml": _bytes(resolved_orch),
    }
    report = {
        "schema_version": 1,
        "status": "native_component_configs_validated",
        "scope": "configuration_only",
        "run_dir": str(run_dir),
        "producer": {
            "module_sha256": _sha(Path(__file__).read_bytes()),
            "packages": {
                name: version(name)
                for name in ("prime-rl-configs", "prime-pydantic-config", "pydantic", "renderers", "verifiers")
            },
        },
        "bound_names": sorted(train_used | orch_used),
        "files": {name: _sha(data) for name, data in files.items()},
        "max_steps": None if resolved_train.get("max_steps") == "None" else resolved_train.get("max_steps"),
        "checkpoint_settings": {"trainer": resolved_train.get("ckpt"), "orchestrator": resolved_orch.get("ckpt")},
        "weight_broadcast": {
            "trainer": resolved_train["weight_broadcast"],
            "orchestrator": resolved_orch["weight_broadcast"],
        },
        "pending": [
            "checkpoint, tokenizer, dataset and exclusion-file identities",
            "inference/judge component configuration and endpoint readiness",
            "execution topology, container and device qualification",
            "launch-time output-state and config checks; if native resume_step=-1 is retained it selects latest when the run output is reused",
        ],
    }
    # mkdir without exist_ok also arbitrates concurrent preparation of the same name.
    output.mkdir(parents=True, mode=0o700)
    for name, data in files.items():
        (output / name).write_bytes(data)
    (output / "handoff.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("--orchestrator", type=Path, required=True)
    parser.add_argument("--inference", type=Path, help="Managed policy config; requires --deployment")
    parser.add_argument("--judge", type=Path, help="Managed frozen rubric judge on one additional node")
    parser.add_argument(
        "--recovery", type=Path, help="Explicit checkpoint capture inputs or sealed stopped-attempt recovery"
    )
    parser.add_argument("--deployment", type=Path, help="Native separated multi-node deployment; requires --inference")
    parser.add_argument(
        "--pin-parent", action="store_true", help="Inventory the shared local parent; no execution support"
    )
    parser.add_argument("--bindings", type=Path, required=True, help="JSON string bindings; no environment expansion")
    parser.add_argument("--output", type=Path, required=True, help="New private directory for bound configs")
    args = parser.parse_args()
    try:
        result = prepare(
            args.trainer,
            args.orchestrator,
            args.bindings,
            args.output,
            inference=args.inference,
            deployment=args.deployment,
            pin_parent=args.pin_parent,
            judge=args.judge,
            recovery=args.recovery,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
