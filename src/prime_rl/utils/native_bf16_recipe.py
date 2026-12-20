"""Generate an ops-owned opt-in fragment from audited actual role receipts."""

import argparse
import hashlib
import json
from pathlib import Path

import tomli_w

from prime_rl.configs.shared import NativeBF16Config
from prime_rl.utils.attention_observer import SOURCE_FILES, require
from prime_rl.utils.native_bf16 import validate_profile
from prime_rl.utils.native_bf16_completion import validate_provider
from prime_rl.utils.rl_observation import digest


def recipe_from_receipts(trainer, sampler):
    sources = {name for names in SOURCE_FILES.values() for name in names}
    for role in (trainer, sampler):
        require(set(role) == {"runtime", "provider"}, "Supply the actual runtime and provider receipt for each role")
        require(
            set(role["runtime"]["sources"]) == sources
            and set(role["runtime"])
            == {
                "packages",
                "sources",
                "torch",
                "hip",
                "environment",
                "device_name",
                "capability",
                "gcn_arch",
                "deterministic_algorithms",
                "float32_matmul_precision",
            },
            "Role receipt is not a complete runtime_pin profile",
        )
    provider = trainer["provider"]
    require(
        set(provider) == {"provider_module", "use_triton_rocm", "compiled_provider", "interface"}
        and isinstance(provider["provider_module"], str)
        and provider["provider_module"],
        "Provider receipt schema differs",
    )
    for key in ("compiled_provider", "interface"):
        identity = provider[key]
        require(
            set(identity) == {"path", "sha256", "bytes"}
            and isinstance(identity["path"], str)
            and Path(identity["path"]).is_absolute()
            and type(identity["bytes"]) is int
            and identity["bytes"] > 0,
            "Provider file receipt schema differs",
        )
    require(
        provider == sampler["provider"], "Role provider receipts differ; audit the installed provider before pinning"
    )
    options = NativeBF16Config(
        provider_sha256=provider["compiled_provider"]["sha256"],
        interface_sha256=provider["interface"]["sha256"],
        trainer_runtime_sha256=digest(trainer["runtime"]),
        sampler_runtime_sha256=digest(sampler["runtime"]),
        blas_preference="cublas",
        sampler_linear="torch",
    ).model_dump()
    validate_provider(provider, options)
    validate_profile(options, "trainer", trainer["runtime"])
    validate_profile(options, "sampler", sampler["runtime"])
    require(
        sampler["runtime"]["environment"]["VLLM_ROCM_USE_SKINNY_GEMM"] == "0",
        "Sampler runtime must be captured after the explicit pre-import skinny disable",
    )
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer-receipt", required=True, type=Path)
    parser.add_argument("--sampler-receipt", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs = [path.read_bytes() for path in (args.trainer_receipt, args.sampler_receipt)]
    options = recipe_from_receipts(*(json.loads(value) for value in inputs))
    fragment = tomli_w.dumps({role: {"native_bf16": options} for role in ("trainer", "inference")})
    with args.output.open("x") as stream:
        stream.write(fragment)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "output_sha256": hashlib.sha256(fragment.encode()).hexdigest(),
                "input_sha256": {
                    role: hashlib.sha256(value).hexdigest() for role, value in zip(("trainer", "sampler"), inputs)
                },
                "recipe_sha256": digest(options),
                "qualification": "unassessed",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
