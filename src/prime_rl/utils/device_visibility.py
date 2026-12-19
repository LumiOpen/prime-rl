"""Map inherited visibility to physical ordinals before splitting a local RL run."""

from collections.abc import Mapping, Sequence


def _ordinals(value: str, name: str) -> list[int]:
    if value.strip() in {"", "-1"}:
        return []
    tokens = [token.strip() for token in value.split(",")]
    if not all(token.isascii() and token.isdecimal() for token in tokens):
        raise ValueError(f"{name} requires integer GPU ordinals; UUID or mixed selectors are not supported")
    result = [int(token) for token in tokens]
    if len(result) != len(set(result)):
        raise ValueError(f"{name} contains duplicate GPU ordinals")
    return result


def physical_gpu_ids(environment: Mapping[str, str], *, rocm: bool) -> list[int] | None:
    """None requests discovery; an explicit empty selector means no visible GPUs.

    ROCr selects physical devices, then HIP/CUDA visibility selects logical
    positions within that list. Both aliases must agree when supplied together.
    """
    if not rocm:
        value = environment.get("CUDA_VISIBLE_DEVICES")
        return None if value is None else _ordinals(value, "CUDA_VISIBLE_DEVICES")
    if "GPU_DEVICE_ORDINAL" in environment and not any(
        name in environment for name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    ):
        raise ValueError(
            "GPU_DEVICE_ORDINAL alone is unsupported; provide the allocation's ROCR_VISIBLE_DEVICES, "
            "HIP_VISIBLE_DEVICES or CUDA_VISIBLE_DEVICES instead of discovering all GPUs"
        )
    aliases = [
        _ordinals(environment[name], name)
        for name in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
        if name in environment
    ]
    if len(aliases) == 2 and aliases[0] != aliases[1]:
        raise ValueError("HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES disagree; retain one logical GPU selection")
    logical = aliases[0] if aliases else None
    physical = environment.get("ROCR_VISIBLE_DEVICES")
    if physical is None:
        return logical
    selected = _ordinals(physical, "ROCR_VISIBLE_DEVICES")
    if logical is None:
        return selected
    if any(index >= len(selected) for index in logical):
        raise ValueError("HIP/CUDA logical GPU selection lies outside ROCR_VISIBLE_DEVICES")
    return [selected[index] for index in logical]


def child_gpu_environment(gpu_ids: Sequence[int], *, rocm: bool) -> dict[str, str]:
    """Bind each child to its physical subset and reset inherited logical masks."""
    if any(type(value) is not int or value < 0 for value in gpu_ids) or len(gpu_ids) != len(set(gpu_ids)):
        raise ValueError("Child GPU selection must contain distinct nonnegative physical ordinals")
    physical = ",".join(map(str, gpu_ids))
    if not rocm:
        return {"CUDA_VISIBLE_DEVICES": physical}
    logical = ",".join(map(str, range(len(gpu_ids))))
    return {
        "ROCR_VISIBLE_DEVICES": physical,
        "HIP_VISIBLE_DEVICES": logical,
        "CUDA_VISIBLE_DEVICES": logical,
        "GPU_DEVICE_ORDINAL": logical,
    }
