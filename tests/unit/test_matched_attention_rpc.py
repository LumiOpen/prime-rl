"""Strict metadata transport without GPUs, vLLM workers or pickle fallback."""

import inspect
import json
from enum import Enum

import msgspec
import pytest
import torch

from prime_rl.utils.matched_attention_rpc import rpc_metadata


class StringLabel(str, Enum):
    VALUE = "stored value"


class DisplayString(str):
    def __str__(self):
        return "display value"


def test_rpc_metadata_roundtrips_actual_torch_version_with_strict_msgpack():
    metadata = {
        "runtime": {"torch": torch.__version__, "hip": None},
        "model_config": {"id2label": {0: "LABEL_0", 1: "LABEL_1"}},
        "workers": [{"rank": 0, "generation": 1, "closed": True}],
        "callback": {"capability": [9, 4], "sources": (torch.__version__,)},
    }
    with pytest.raises(TypeError, match="TorchVersion"):
        msgspec.msgpack.encode(metadata)

    @rpc_metadata
    def response():
        return metadata

    result = response()
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(result))
    assert type(decoded["runtime"]["torch"]) is str
    assert decoded["runtime"]["torch"] == str(torch.__version__)
    assert decoded["model_config"]["id2label"] == {0: "LABEL_0", 1: "LABEL_1"}
    assert decoded["workers"] == metadata["workers"]
    assert decoded["callback"]["sources"] == [str(torch.__version__)]
    assert json.dumps(result, sort_keys=True, allow_nan=False) == json.dumps(metadata, sort_keys=True, allow_nan=False)
    assert type(metadata["runtime"]["torch"]) is torch.torch_version.TorchVersion
    assert result is not metadata and result["runtime"] is not metadata["runtime"]


@pytest.mark.parametrize("value", [StringLabel.VALUE, DisplayString("stored value")])
def test_rpc_metadata_preserves_stored_string_instead_of_display_override(value):
    metadata = {value: {"value": value}}

    @rpc_metadata
    def response():
        return metadata

    result = response()
    assert result == {"stored value": {"value": "stored value"}}
    assert type(next(iter(result))) is str
    assert type(result["stored value"]["value"]) is str
    assert msgspec.msgpack.decode(msgspec.msgpack.encode(result)) == result
    assert json.dumps(result, sort_keys=True, allow_nan=False) == json.dumps(metadata, sort_keys=True, allow_nan=False)


@pytest.mark.parametrize(
    "value,error",
    [(object(), TypeError), (torch.ones(1), TypeError), (float("nan"), ValueError), (float("inf"), ValueError)],
)
def test_rpc_metadata_rejects_unsupported_values_before_transport(value, error):
    @rpc_metadata
    def response():
        return {"workers": [{"unsupported": value}]}

    with pytest.raises(error, match="diagnostic RPC metadata"):
        response()


def test_rpc_metadata_preserves_signature_and_propagates_worker_failure():
    def response(self, context, arm, reference=None):
        raise RuntimeError("Worker context mismatch")

    wrapped = rpc_metadata(response)
    assert inspect.signature(wrapped) == inspect.signature(response)
    with pytest.raises(RuntimeError, match="Worker context mismatch"):
        wrapped(None, {}, "native")
