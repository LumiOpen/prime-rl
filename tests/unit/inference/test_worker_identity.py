"""Pure topology joins distinguish runtime observations from selector mappings."""

import copy

import pytest

from prime_rl.inference.worker_identity import validate_nonce, validate_workers


@pytest.fixture
def observations():
    return [
        {
            "schema_version": 1,
            "nonce": "a" * 32,
            "hostname": "judge",
            "pid": 100 + rank,
            "pid_start_ticks": 1000 + rank,
            "rank": rank,
            "world_size": 2,
            "tp_rank": rank,
            "tp_world_size": 2,
            "worker_rank": rank,
            "worker_local_rank": rank,
            "worker_device_index": rank,
            "current_device": rank,
            "visible_devices": 2,
            "rocm": True,
            "selectors": {"ROCR_VISIBLE_DEVICES": "4,6", "HIP_VISIBLE_DEVICES": "0,1", "CUDA_VISIBLE_DEVICES": "0,1"},
            "device": {"uuid": f"GPU-{rank}"},
        }
        for rank in range(2)
    ]


def check(rows):
    return validate_workers(rows, nonce="a" * 32, assigned=[4, 6], owners={100: 1000, 101: 1001}, hostname="judge")


@pytest.mark.parametrize("uuids", [True, False])
def test_worker_identity_preserves_physical_mapping_limits(observations, uuids):
    original = copy.deepcopy(observations)
    if not uuids:
        for row in observations:
            row["device"]["uuid"] = None
        original = copy.deepcopy(observations)
    result = check(observations)
    assert observations == original
    assert result["observed_tp_ranks"] == result["observed_current_devices"] == [0, 1]
    assert result["selector_derived_physical_ordinals"] == [4, 6]
    assert result["all_device_uuids_observed"] is uuids


@pytest.mark.parametrize(
    "field,value",
    [
        ("nonce", "b" * 32),
        ("schema_version", 2),
        ("hostname", "other"),
        ("pid", 300),
        ("pid_start_ticks", 999),
        ("rank", 1),
        ("world_size", 1),
        ("tp_rank", 1),
        ("tp_world_size", 1),
        ("worker_rank", 1),
        ("worker_local_rank", 1),
        ("worker_device_index", 1),
        ("current_device", 1),
        ("visible_devices", 8),
        ("rocm", "true"),
        ("pid", True),
        ("selectors", {"ROCR_VISIBLE_DEVICES": "0,1"}),
        ("device", {"uuid": "GPU-1"}),
    ],
)
def test_worker_identity_rejects_stale_or_inconsistent_observation(observations, field, value):
    observations[0][field] = value
    with pytest.raises(ValueError):
        check(observations)


@pytest.mark.parametrize("population", [[], [0], [0, 0], [0, 1, 1]])
def test_worker_identity_requires_complete_unique_population(observations, population):
    with pytest.raises(ValueError):
        check([observations[index] for index in population])


@pytest.mark.parametrize("nonce", [None, "", "a" * 31, "g" * 32, "a" * 32 + "\n"])
def test_worker_identity_nonce_is_bounded(nonce):
    with pytest.raises(ValueError):
        validate_nonce(nonce)
