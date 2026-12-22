"""Actual native tensor framing over a CPU collective port; no NCCL/GPU qualification."""

import copy
import pickle
import uuid
from collections import deque

import pytest
import torch

from prime_rl.utils.nccl_transfer import NCCLStreamDigest, broadcast_state_dict, receive_state_dict


def test_five_update_example_reaches_v1_before_unchanged_final_dispatch_exception():
    import ast
    import asyncio
    import logging
    import time
    from pathlib import Path
    from types import SimpleNamespace as NS

    root = Path(__file__).parents[2]
    orchestrator = ast.parse((root / "src/prime_rl/orchestrator/orchestrator.py").read_text())
    method = next(
        node
        for node in ast.walk(orchestrator)
        if isinstance(node, ast.FunctionDef) and node.name == "update_dispatch_gate"
    )
    lag = next(
        node
        for node in orchestrator.body
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TARGET_LAG" for t in node.targets)
    )
    scope = {"time": time, "get_logger": lambda: logging.getLogger("schedule")}
    exec(compile(ast.Module(body=[lag, method], type_ignores=[]), "native-schedule", "exec"), scope)
    trainer = ast.parse((root / "src/prime_rl/trainer/rl/train.py").read_text())
    skip = next(
        node.value
        for node in ast.walk(trainer)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "nccl_broadcast_unused" for t in node.targets)
    )
    skip = compile(ast.Expression(skip), "native-final-broadcast-rule", "eval")
    gate = asyncio.Event()
    gate.set()
    owner = NS(
        config=NS(weight_broadcast=NS(type="nccl"), max_steps=5),
        progress=NS(step=3),
        policy=NS(version=0),
        dispatcher=NS(dispatch_allowed=gate),
        gate_closed_at=None,
        wait_for_policy_time=0,
    )
    scope["update_dispatch_gate"](owner)
    assert not gate.is_set()
    owner.policy.version = 1
    scope["update_dispatch_gate"](owner)
    assert gate.is_set()  # A new request can now use the completed v1 transfer.
    for horizon, expected in [(2, []), (5, [1, 2, 3])]:
        owner.config.max_steps = horizon
        broadcasts = [
            step
            for step in range(1, horizon + 1)
            if not eval(skip, {"config": owner.config, "progress": NS(step=step)})
        ]
        assert broadcasts == expected


class CPUCollective:
    device = torch.device("cpu")

    def __init__(self, wire, sender):
        self.wire, self.sender = wire, sender

    def broadcast(self, tensor, src):
        assert src == 0
        if self.sender:
            self.wire.append(tensor.clone())
        else:
            source = self.wire.popleft()
            assert tensor.dtype == source.dtype and tensor.shape == source.shape
            tensor.copy_(source)


@pytest.fixture
def transfer():
    weights = {
        "embed.weight": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3),
        "model.layers.0.weight": torch.arange(4, dtype=torch.bfloat16).reshape(2, 2),
    }
    schema = {name: {"shape": list(tensor.shape), "dtype": "BF16"} for name, tensor in weights.items()}
    identity = str(uuid.uuid4())
    return weights, schema, identity


@pytest.mark.parametrize("corruption", [None, "bytes", "metadata_order"])
def test_native_wire_roundtrip_and_content_identity(transfer, corruption):
    weights, schema, identity = transfer
    wire = deque()
    sender, receiver = (NCCLStreamDigest(identity, 1, schema) for _ in range(2))
    broadcast_state_dict(weights, CPUCollective(wire, True), sender)
    if corruption == "bytes":
        wire[-1][-1] += 1
    elif corruption == "metadata_order":
        metadata = pickle.loads(bytes(wire[1].numpy()))
        metadata[torch.bfloat16].reverse()
        payload = pickle.dumps(metadata)
        wire[0] = torch.tensor([len(payload)], dtype=torch.long)
        wire[1] = torch.ByteTensor(list(payload))
    received = dict(receive_state_dict(CPUCollective(wire, False), receiver))
    assert not wire
    if corruption:
        assert sender.finish()["stream_sha256"] != receiver.finish()["stream_sha256"]
    else:
        assert sender.finish() == receiver.finish()
        assert all(torch.equal(received[name], tensor) for name, tensor in weights.items())


@pytest.mark.parametrize("fault", ["dtype", "shape", "duplicate", "numel", "missing", "extra_frame", "early_exit"])
def test_observed_wire_rejects_schema_and_incomplete_streams(transfer, fault):
    weights, schema, identity = transfer
    wire = deque()
    sender = NCCLStreamDigest(identity, 1, schema)
    receiver = NCCLStreamDigest(identity, 1, schema)
    broadcast_state_dict(weights, CPUCollective(wire, True), sender)
    if fault in {"dtype", "shape", "duplicate", "numel"}:
        metadata = pickle.loads(bytes(wire[1].numpy()))
        name, shape, numel = metadata[torch.bfloat16][0]
        if fault == "dtype":
            metadata = {torch.float32: metadata[torch.bfloat16]}
        elif fault == "shape":
            metadata[torch.bfloat16][0] = name, (3, 2), numel
        elif fault == "duplicate":
            metadata[torch.bfloat16][1] = name, shape, numel
        else:
            metadata[torch.bfloat16][0] = name, shape, numel + 1
        payload = pickle.dumps(metadata)
        wire[0] = torch.tensor([len(payload)], dtype=torch.long)
        wire[1] = torch.ByteTensor(list(payload))
        with pytest.raises(ValueError, match="schema|dtype"):
            list(receive_state_dict(CPUCollective(wire, False), receiver))
        return
    if fault == "missing":
        missing = copy.deepcopy(schema)
        missing["missing.weight"] = {"shape": [1], "dtype": "BF16"}
        receiver = NCCLStreamDigest(identity, 1, missing)
    iterator = receive_state_dict(CPUCollective(wire, False), receiver)
    if fault == "early_exit":
        next(iterator)
    else:
        list(iterator)
    if fault == "extra_frame":
        with pytest.raises(ValueError, match="extra"):
            receiver.frame({torch.bfloat16: [("extra", (1,), 1)]})
    else:
        with pytest.raises(ValueError, match="complete"):
            receiver.finish()


def test_disabled_stream_observation_preserves_native_mixed_dtype_wire():
    weights = {"float": torch.arange(3, dtype=torch.float32), "integer": torch.arange(4, dtype=torch.int64)}
    wire = deque()
    broadcast_state_dict(weights, CPUCollective(wire, True))
    received = dict(receive_state_dict(CPUCollective(wire, False)))
    assert not wire
    assert all(
        torch.equal(received[name], tensor) and received[name].dtype == tensor.dtype for name, tensor in weights.items()
    )
