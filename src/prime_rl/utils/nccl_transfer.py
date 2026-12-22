"""Native NCCL tensor framing and optional exact wire-stream observation."""

import hashlib
import json
import math
import pickle
import struct
import uuid

import torch
from torch.distributed.tensor import DTensor


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class NCCLStreamDigest:
    """Hash the existing wire buffers without casting or changing tensor contents."""

    def __init__(self, transfer_id, frame_count, schema):
        uuid.UUID(transfer_id)
        if type(frame_count) is not int or frame_count < 1 or not schema:
            raise ValueError("NCCL transfer requires a positive frame count and a complete parent schema")
        if any(row["dtype"] != "BF16" for row in schema.values()):
            raise ValueError("Observed NCCL transfer requires a BF16 parent schema")
        self.schema = schema
        self.frame_count = frame_count
        self.frames = 0
        self.frame_open = False
        self.names = set()
        self.pending = []
        self.bytes = 0
        self.hasher = hashlib.sha256()
        self._metadata(["prime_rl_nccl_stream_v1", transfer_id, frame_count, schema])

    def _metadata(self, value):
        data = _canonical(value)
        self.hasher.update(struct.pack("!Q", len(data)))
        self.hasher.update(data)

    def frame(self, metadata):
        if self.frame_open or self.frames >= self.frame_count or not isinstance(metadata, dict) or not metadata:
            raise ValueError("NCCL stream has an incomplete, extra or empty frame")
        canonical, pending, names = [], [], set()
        for dtype, items in metadata.items():
            if dtype != torch.bfloat16 or not isinstance(items, list) or not items:
                raise ValueError("NCCL frame has unsupported dtype or empty tensor group")
            group, total = [], 0
            for name, shape, numel in items:
                if (
                    not isinstance(name, str)
                    or not name
                    or name in self.names | names
                    or name not in self.schema
                    or not isinstance(shape, (list, tuple))
                    or any(type(size) is not int or size < 0 for size in shape)
                    or type(numel) is not int
                    or numel != math.prod(shape)
                    or self.schema[name] != {"shape": list(shape), "dtype": "BF16"}
                ):
                    raise ValueError("NCCL frame tensor differs from the exact parent schema")
                names.add(name)
                group.append([name, list(shape), numel])
                total += numel
            canonical.append([str(dtype), group])
            pending.append((dtype, total))
        self._metadata(canonical)
        self.names.update(names)
        self.pending = pending
        self.frames += 1
        self.frame_open = True

    def buffer(self, dtype, tensor):
        if (
            not self.pending
            or self.pending[0] != (dtype, tensor.numel())
            or tensor.dtype != dtype
            or tensor.ndim != 1
            or not tensor.is_contiguous()
        ):
            raise ValueError("NCCL wire buffer differs from its announced tensor group")
        self.pending.pop(0)
        data = memoryview(tensor.detach().view(torch.uint8).cpu().numpy())
        self.hasher.update(struct.pack("!Q", len(data)))
        self.hasher.update(data)
        self.bytes += len(data)

    def frame_complete(self):
        if not self.frame_open or self.pending:
            raise ValueError("NCCL frame has not consumed every announced wire buffer")
        self.frame_open = False

    def finish(self):
        if self.frame_open or self.frames != self.frame_count or self.names != self.schema.keys():
            raise ValueError("NCCL stream did not cover the complete parent schema and frame count")
        return {
            "stream_sha256": self.hasher.hexdigest(),
            "schema_sha256": hashlib.sha256(_canonical(self.schema)).hexdigest(),
            "frames": self.frames,
            "tensors": len(self.names),
            "bytes": self.bytes,
        }


def broadcast_integer(integer, communicator):
    integer_tensor = torch.tensor([integer], dtype=torch.long).to(communicator.device)
    communicator.broadcast(integer_tensor, src=0)


def receive_integer(communicator):
    integer_tensor = torch.tensor([10], dtype=torch.long).to(communicator.device)
    communicator.broadcast(integer_tensor, src=0)
    return int(integer_tensor.item())


def broadcast_state_dict(state_dict, communicator, stream_hasher=None):
    dtype_groups = {}
    for key, value in state_dict.items():
        if isinstance(value, DTensor):
            raise ValueError("DTensor must be resolved before NCCL broadcast")
        dtype_groups.setdefault(value.dtype, []).append((key, value))
    metadata = {
        dtype: [(key, value.shape, value.numel()) for key, value in items] for dtype, items in dtype_groups.items()
    }
    if stream_hasher is not None:
        stream_hasher.frame(metadata)
    state = pickle.dumps(metadata)
    size_tensor = torch.tensor([len(state)], dtype=torch.long).to(communicator.device)
    communicator.broadcast(size_tensor, src=0)
    state_tensor = torch.ByteTensor(list(state)).to(communicator.device)
    communicator.broadcast(state_tensor, src=0)
    for dtype, items in dtype_groups.items():
        concatenated = torch.cat([value.flatten() for _, value in items])
        if stream_hasher is not None:
            stream_hasher.buffer(dtype, concatenated)
        communicator.broadcast(concatenated, src=0)
        del concatenated
    if stream_hasher is not None:
        stream_hasher.frame_complete()


def receive_state_dict(communicator, stream_hasher=None):
    size_tensor = torch.tensor([10], dtype=torch.long).to(communicator.device)
    communicator.broadcast(size_tensor, src=0)
    state_tensor = torch.empty(int(size_tensor.item()), dtype=torch.uint8).to(communicator.device)
    communicator.broadcast(state_tensor, src=0)
    metadata = pickle.loads(bytes(state_tensor.cpu().numpy()))
    if stream_hasher is not None:
        stream_hasher.frame(metadata)
    for dtype, items in metadata.items():
        total = sum(numel for _, _, numel in items)
        concatenated = torch.empty(total, dtype=dtype, device=communicator.device)
        communicator.broadcast(concatenated, src=0)
        if stream_hasher is not None:
            stream_hasher.buffer(dtype, concatenated)
        offset = 0
        for key, shape, numel in items:
            tensor = concatenated[offset : offset + numel].view(shape).clone()
            offset += numel
            try:
                yield key, tensor
            finally:
                del tensor
        del concatenated
    if stream_hasher is not None:
        stream_hasher.frame_complete()
