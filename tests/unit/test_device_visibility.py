"""Pure visibility contracts; CPU tests do not establish physical GPU identity."""

import pytest

from prime_rl.utils.device_visibility import child_gpu_environment, physical_gpu_ids


@pytest.mark.parametrize(
    "environment, expected",
    [
        ({}, None),
        ({"ROCR_VISIBLE_DEVICES": "2,5,7"}, [2, 5, 7]),
        ({"ROCR_VISIBLE_DEVICES": "2,5,7", "HIP_VISIBLE_DEVICES": "2,0"}, [7, 2]),
        ({"ROCR_VISIBLE_DEVICES": "2,5,7", "CUDA_VISIBLE_DEVICES": "1"}, [5]),
        ({"ROCR_VISIBLE_DEVICES": "2,5,7", "HIP_VISIBLE_DEVICES": "1", "CUDA_VISIBLE_DEVICES": "1"}, [5]),
        ({"HIP_VISIBLE_DEVICES": "2, 5,7"}, [2, 5, 7]),
        ({"CUDA_VISIBLE_DEVICES": "2,5"}, [2, 5]),
        ({"ROCR_VISIBLE_DEVICES": ""}, []),
        ({"ROCR_VISIBLE_DEVICES": "-1"}, []),
        ({"ROCR_VISIBLE_DEVICES": "2,5", "HIP_VISIBLE_DEVICES": ""}, []),
        ({"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "-1"}, []),
    ],
)
def test_rocm_composes_physical_and_logical_visibility(environment, expected):
    assert physical_gpu_ids(environment, rocm=True) == expected


@pytest.mark.parametrize(
    "environment, message",
    [
        ({"GPU_DEVICE_ORDINAL": "2,5"}, "GPU_DEVICE_ORDINAL alone is unsupported"),
        ({"HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "1"}, "disagree"),
        ({"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "0"}, "disagree"),
        ({"ROCR_VISIBLE_DEVICES": "2,5", "HIP_VISIBLE_DEVICES": "2"}, "outside"),
        ({"ROCR_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "0"}, "outside"),
        ({"ROCR_VISIBLE_DEVICES": "2,2"}, "duplicate"),
        ({"HIP_VISIBLE_DEVICES": "0,0"}, "duplicate"),
        ({"CUDA_VISIBLE_DEVICES": "0,"}, "integer"),
        ({"ROCR_VISIBLE_DEVICES": "GPU-abcdef"}, "UUID"),
        ({"HIP_VISIBLE_DEVICES": "-2"}, "integer"),
        ({"HIP_VISIBLE_DEVICES": "１"}, "integer"),
    ],
)
def test_ambiguous_or_unsupported_selection_fails_before_launch(environment, message):
    with pytest.raises(ValueError, match=message):
        physical_gpu_ids(environment, rocm=True)


def test_each_rocm_child_receives_its_physical_partition_with_consistent_logical_aliases():
    inherited = {"ROCR_VISIBLE_DEVICES": "2,3,4,5,6", "HIP_VISIBLE_DEVICES": "0,1,2,3,4"}
    available = physical_gpu_ids(inherited, rocm=True)
    sampler = {**inherited, **child_gpu_environment(available[:1], rocm=True)}
    trainer = {**inherited, **child_gpu_environment(available[1:], rocm=True)}
    assert sampler["ROCR_VISIBLE_DEVICES"] == "2"
    assert sampler["HIP_VISIBLE_DEVICES"] == sampler["CUDA_VISIBLE_DEVICES"] == sampler["GPU_DEVICE_ORDINAL"] == "0"
    assert trainer["ROCR_VISIBLE_DEVICES"] == "3,4,5,6"
    assert trainer["HIP_VISIBLE_DEVICES"] == trainer["CUDA_VISIBLE_DEVICES"] == trainer["GPU_DEVICE_ORDINAL"] == "0,1,2,3"
    assert physical_gpu_ids(sampler, rocm=True) == [2]
    assert physical_gpu_ids(trainer, rocm=True) == [3, 4, 5, 6]


def test_nvidia_uses_cuda_selection_without_rocm_aliases():
    assert physical_gpu_ids({"ROCR_VISIBLE_DEVICES": "7", "HIP_VISIBLE_DEVICES": "1"}, rocm=False) is None
    assert physical_gpu_ids({"CUDA_VISIBLE_DEVICES": "5,2", "ROCR_VISIBLE_DEVICES": "7"}, rocm=False) == [5, 2]
    assert physical_gpu_ids({"CUDA_VISIBLE_DEVICES": ""}, rocm=False) == []
    assert child_gpu_environment([5, 2], rocm=False) == {"CUDA_VISIBLE_DEVICES": "5,2"}


@pytest.mark.parametrize("selection", [[-1], [True], [1, 1], ["1"]])
def test_child_selection_rejects_invalid_physical_ownership(selection):
    with pytest.raises(ValueError, match="distinct nonnegative"):
        child_gpu_environment(selection, rocm=True)


def test_empty_child_masks_cannot_restore_unrestricted_visibility():
    assert child_gpu_environment([], rocm=True) == {
        "ROCR_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "", "GPU_DEVICE_ORDINAL": ""
    }
