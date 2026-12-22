"""Launch-bound metadata for the native request-drained NCCL transfer path."""

import hashlib
import json
import math
import os
import socket
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from prime_rl.utils.rl_observation import ENV, ID_ENV, digest


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _deadline(timeout):
    _need(not isinstance(timeout, bool) and math.isfinite(timeout) and timeout > 0, "NCCL timeout must be positive")
    return time.monotonic() + timeout


@dataclass(frozen=True)
class NCCLReloadRequest:
    reload_id: str
    transfer_dir: str
    transfer_id: str
    descriptor_sha256: str
    step: int
    expected_generation: int
    transport: str = "nccl"

    def __post_init__(self):
        _need(self.transport == "nccl", "NCCL reload requires an explicit nccl transport")
        _need(isinstance(self.reload_id, str) and bool(self.reload_id.strip()), "Missing NCCL reload identity")
        uuid.UUID(self.transfer_id)
        _need(_sha(self.descriptor_sha256), "Invalid NCCL descriptor digest")
        _need(Path(self.transfer_dir).is_absolute(), "NCCL transfer directory must be absolute")
        _need(
            all(type(v) is int and v >= 0 for v in (self.step, self.expected_generation)),
            "NCCL step and generation must be nonnegative integers",
        )


@dataclass(frozen=True)
class TransportContract:
    type: str = "filesystem"
    host: str | None = None
    port: int | None = None
    inference_world_size: int = 1
    timeout: float = 720.0

    @classmethod
    def from_config(cls, config):
        if config is None or config.type == "filesystem":
            return cls()
        _need(
            config.type == "nccl" and config.quantize_in_weight_transfer is False,
            "Unsupported native transfer contract",
        )
        _need(isinstance(config.host, str) and bool(config.host), "NCCL rendezvous host is missing")
        _need(type(config.port) is int and 1024 <= config.port <= 65535, "NCCL rendezvous port is invalid")
        _need(type(config.inference_world_size) is int and config.inference_world_size > 0, "NCCL roster is invalid")
        _deadline(config.timeout)
        return cls("nccl", config.host, config.port, config.inference_world_size, float(config.timeout))


def write_record(path, value):
    """Publish a complete durable JSON record without replacing an existing record."""
    path = Path(path)
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        with temporary.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)
    return hashlib.sha256(raw).hexdigest()


def fail_transfer_group(reason):
    directory = Path(os.environ[ENV])
    directory.mkdir(parents=True, exist_ok=True)
    try:
        write_record(
            directory / "nccl-failed.json",
            {
                "observation_id": str(uuid.UUID(os.environ[ID_ENV])),
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "reason": reason,
            },
        )
    except FileExistsError:
        pass  # The first immutable failure already requires whole-group teardown.


def _read_record(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _need(key not in result, "Duplicate NCCL record key")
            result[key] = value
        return result

    path = Path(path)
    _need(not path.is_symlink(), "NCCL records cannot be symlinks")
    raw = path.read_bytes()
    value = json.loads(raw, object_pairs_hook=unique)
    _need(isinstance(value, dict), "NCCL record must be an object")
    return value, raw


def read_record(path):
    return _read_record(path)[0]


def parent_schema(path):
    from safetensors import safe_open

    schema = {}
    locations = {}
    for shard in sorted(Path(path).glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                _need(name not in schema, "Duplicate parent tensor for NCCL transfer")
                tensor = tensors.get_slice(name)
                schema[name] = {"shape": tensor.get_shape(), "dtype": tensor.get_dtype()}
                locations[name] = shard.name
    _need(schema and all(row["dtype"] == "BF16" for row in schema.values()), "NCCL requires a complete BF16 parent")
    index = Path(path) / "model.safetensors.index.json"
    if index.exists():
        _need(read_record(index).get("weight_map") == locations, "NCCL parent index differs from its tensor schema")
    return schema


def create_transfer(step_dir, *, step, optimizer_steps_completed, receiver_count, frame_count, schema):
    _need(type(step) is int and step >= 0, "Invalid NCCL policy step")
    _need(type(optimizer_steps_completed) is int and optimizer_steps_completed >= 0, "Invalid optimizer count")
    _need(type(receiver_count) is int and receiver_count > 0, "Invalid NCCL receiver count")
    _need(type(frame_count) is int and frame_count > 0, "Invalid NCCL frame count")
    identity = str(uuid.uuid4())
    step_dir = Path(step_dir).resolve()
    _need(step_dir.name == f"step_{step}" and step_dir.parent.name == "broadcasts", "NCCL step path differs")
    step_dir.mkdir(parents=True, exist_ok=True)
    transfers = step_dir / "nccl"
    transfers.mkdir()
    directory = transfers / identity
    directory.mkdir()
    descriptor = {
        "schema_version": 1,
        "transport": "nccl",
        "transfer_id": identity,
        "observation_id": str(uuid.UUID(os.environ[ID_ENV])),
        "run_directory": str(step_dir.parents[1]),
        "step": step,
        "update_kind": "optimizer_update" if optimizer_steps_completed else "startup",
        "optimizer_steps_completed": optimizer_steps_completed,
        "receiver_count": receiver_count,
        "frame_count": frame_count,
        "schema_sha256": digest(schema),
        "sender": {"host": socket.gethostname(), "pid": os.getpid()},
    }
    write_record(directory / "descriptor.json", descriptor)
    return load_transfer(directory, observation_id=descriptor["observation_id"])


def load_transfer(directory, request=None, *, observation_id):
    directory = Path(directory)
    _need(directory.is_absolute() and directory == directory.resolve(), "NCCL transfer path must be canonical")
    descriptor, raw = _read_record(directory / "descriptor.json")
    _need(
        descriptor["schema_version"] == 1
        and descriptor["transport"] == "nccl"
        and str(uuid.UUID(descriptor["transfer_id"])) == directory.name
        and descriptor["observation_id"] == str(uuid.UUID(observation_id))
        and descriptor["update_kind"] in {"startup", "optimizer_update"}
        and type(descriptor["optimizer_steps_completed"]) is int
        and descriptor["optimizer_steps_completed"] >= 0
        and (descriptor["update_kind"] == "startup") == (descriptor["optimizer_steps_completed"] == 0)
        and type(descriptor["receiver_count"]) is int
        and descriptor["receiver_count"] > 0
        and type(descriptor["frame_count"]) is int
        and descriptor["frame_count"] > 0
        and _sha(descriptor["schema_sha256"]),
        "NCCL transfer descriptor differs from this launch or has invalid fields",
    )
    expected = Path(descriptor["run_directory"]) / "broadcasts" / f"step_{descriptor['step']}" / "nccl" / directory.name
    _need(directory == expected, "NCCL transfer directory differs from its run and step")
    sha = hashlib.sha256(raw).hexdigest()
    if request is not None:
        _need(
            request.transfer_dir == str(directory)
            and request.transfer_id == descriptor["transfer_id"]
            and request.descriptor_sha256 == sha
            and request.step == descriptor["step"],
            "NCCL transfer descriptor differs from the requested identity",
        )
    return {"directory": str(directory), "descriptor_sha256": sha, "descriptor": descriptor}


def transfer_for_step(step_dir, *, observation_id):
    step_dir = Path(step_dir).resolve()
    _need(not list(step_dir.glob("*.safetensors")), "NCCL step cannot also contain filesystem weights")
    directories = list((step_dir / "nccl").iterdir())
    _need(len(directories) == 1 and directories[0].is_dir(), "NCCL step must have exactly one transfer")
    return load_transfer(directories[0], observation_id=observation_id)


def wait_transfer_for_step(step_dir, *, observation_id, timeout):
    """Wait for the sender's descriptor publication before resolving its identity."""
    deadline = _deadline(timeout)
    stable = Path(step_dir) / "STABLE"
    while not stable.is_file():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("NCCL sender did not publish STABLE before the transfer timeout")
        time.sleep(min(0.05, remaining))
    return transfer_for_step(step_dir, observation_id=observation_id)


def receiver_ready(transfer, request, *, engine_id, rank):
    descriptor = transfer["descriptor"]
    _need(type(rank) is int and 1 <= rank <= descriptor["receiver_count"], "NCCL receiver rank is outside the roster")
    uuid.UUID(engine_id)
    record = {
        "observation_id": descriptor["observation_id"],
        "transfer_id": descriptor["transfer_id"],
        "descriptor_sha256": transfer["descriptor_sha256"],
        "engine_id": engine_id,
        "expected_generation": request.expected_generation,
        "reload_id": request.reload_id,
        "nccl_rank": rank,
        "host": socket.gethostname(),
        "pid": os.getpid(),
    }
    write_record(Path(transfer["directory"]) / f"ready-{rank}.json", record)
    return record


def _roster(transfer):
    descriptor = transfer["descriptor"]
    directory = Path(transfer["directory"])
    expected = {f"ready-{rank}.json" for rank in range(1, descriptor["receiver_count"] + 1)}
    present = {p.name for p in directory.glob("ready-*.json")}
    _need(present <= expected, "NCCL readiness has a foreign receiver rank")
    if present != expected:
        return None
    rows = [read_record(directory / f"ready-{rank}.json") for rank in range(1, descriptor["receiver_count"] + 1)]
    for rank, row in enumerate(rows, 1):
        _need(
            row["nccl_rank"] == rank
            and row["observation_id"] == descriptor["observation_id"]
            and row["transfer_id"] == descriptor["transfer_id"]
            and row["descriptor_sha256"] == transfer["descriptor_sha256"]
            and type(row["expected_generation"]) is int
            and row["expected_generation"] >= 0
            and isinstance(row["reload_id"], str)
            and row["reload_id"]
            and isinstance(row["host"], str)
            and row["host"]
            and type(row["pid"]) is int
            and row["pid"] > 0,
            "NCCL receiver readiness differs from its launch, transfer or rank",
        )
        uuid.UUID(row["engine_id"])
    _need(len({row["engine_id"] for row in rows}) == len(rows), "NCCL receivers share an engine lifetime")
    _need(len({(row["host"], row["pid"]) for row in rows}) == len(rows), "NCCL receiver processes are not unique")
    _need(len({row["expected_generation"] for row in rows}) == 1, "NCCL receivers disagree on predecessor generation")
    return rows


def sender_go(transfer, timeout):
    directory = Path(transfer["directory"])
    deadline = _deadline(timeout)
    try:
        while True:
            _need(not list(directory.glob("reject-*.json")), "NCCL receiver rejected transfer prevalidation")
            rows = _roster(transfer)
            if rows is not None:
                result = {"transfer_id": transfer["descriptor"]["transfer_id"], "roster_sha256": digest(rows)}
                write_record(directory / "go.json", result)
                return rows
            if time.monotonic() >= deadline:
                raise TimeoutError("NCCL receiver readiness timed out before collective entry")
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))
    except BaseException as error:
        write_record(
            directory / "abort.json",
            {"transfer_id": transfer["descriptor"]["transfer_id"], "error": type(error).__name__},
        )
        raise


def receiver_wait_go(transfer, ready, timeout):
    directory = Path(transfer["directory"])
    deadline = _deadline(timeout)
    while True:
        _need(not (directory / "abort.json").exists(), "NCCL sender aborted before collective entry")
        if (directory / "go.json").exists():
            go = read_record(directory / "go.json")
            rows = _roster(transfer)
            _need(
                rows is not None
                and ready in rows
                and go == {"transfer_id": transfer["descriptor"]["transfer_id"], "roster_sha256": digest(rows)},
                "NCCL go record does not bind this receiver and the complete roster",
            )
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("NCCL go record timed out before collective entry")
        time.sleep(min(0.05, max(0, deadline - time.monotonic())))


def receiver_reject(transfer, rank, error):
    write_record(
        Path(transfer["directory"]) / f"reject-{rank}.json",
        {"transfer_id": transfer["descriptor"]["transfer_id"], "nccl_rank": rank, "error": type(error).__name__},
    )


def sender_completed(transfer, stream, roster, elapsed_s):
    descriptor = transfer["descriptor"]
    _need(stream["schema_sha256"] == descriptor["schema_sha256"], "NCCL sender schema differs")
    _need(stream["frames"] == descriptor["frame_count"], "NCCL sender frame count differs")
    record = {
        "descriptor": descriptor,
        "descriptor_sha256": transfer["descriptor_sha256"],
        "stream": stream,
        "receivers": roster,
        "elapsed_s": elapsed_s,
        "hashing": "full wire buffers: device-to-host copies and CPU SHA256 on the transfer critical path",
    }
    receipt = write_record(Path(transfer["directory"]) / "sender-completed.json", record)
    return record, receipt


def receiver_completed(transfer, stream, ready, timeout):
    path = Path(transfer["directory"]) / "sender-completed.json"
    deadline = _deadline(timeout)
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("NCCL sender completion timed out; restart the entire transfer group")
        time.sleep(min(0.05, max(0, deadline - time.monotonic())))
    record, raw = _read_record(path)
    _need(
        record["descriptor"] == transfer["descriptor"]
        and record["descriptor_sha256"] == transfer["descriptor_sha256"]
        and record["stream"] == stream
        and record["receivers"] == _roster(transfer)
        and ready in record["receivers"],
        "NCCL received stream differs from the completed sender transfer",
    )
    return {
        "transport": "nccl",
        "transfer_id": transfer["descriptor"]["transfer_id"],
        "transfer_dir": transfer["directory"],
        "descriptor_sha256": transfer["descriptor_sha256"],
        "sender_receipt": hashlib.sha256(raw).hexdigest(),
        "stream_sha256": stream["stream_sha256"],
        "schema_sha256": stream["schema_sha256"],
    }


def weight_source(state, *, observed=False):
    """Normalize the pinned filesystem contract or validate an explicit NCCL source."""
    if "weight_source" not in state:
        checkpoint = (
            state["checkpoint"]
            if observed
            else {"directory": state["weight_dir"], "content_sha256": state["checkpoint_sha256"]}
        )
        return {
            "transport": "filesystem",
            "directory": checkpoint["directory"],
            "content_sha256": checkpoint["content_sha256"],
        }
    _need(
        not {"checkpoint", "checkpoint_sha256", "weight_dir"}.intersection(state),
        "NCCL source cannot also declare filesystem checkpoint identity",
    )
    source = state["weight_source"]
    fields = {
        "transport",
        "transfer_id",
        "transfer_dir",
        "descriptor_sha256",
        "sender_receipt",
        "stream_sha256",
        "schema_sha256",
    }
    _need(
        isinstance(source, dict) and set(source) == fields and source["transport"] == "nccl",
        "Invalid NCCL weight source",
    )
    uuid.UUID(source["transfer_id"])
    _need(Path(source["transfer_dir"]).is_absolute(), "Invalid NCCL source directory")
    _need(
        all(_sha(source[field]) for field in fields - {"transport", "transfer_id", "transfer_dir"}),
        "Invalid NCCL source receipt",
    )
    return dict(source)


def request_source_matches(state, request):
    source = weight_source(state)
    if request.get("transport", "filesystem") == "filesystem":
        return source == {
            "transport": "filesystem",
            "directory": str(Path(request["weight_dir"]).resolve()),
            "content_sha256": request["checkpoint_sha256"],
        }
    return source["transport"] == "nccl" and all(
        source[key] == request[key] for key in ("transfer_id", "transfer_dir", "descriptor_sha256")
    )


def load_start_matches(start, completed):
    source = weight_source(completed, observed=True)
    if source["transport"] == "filesystem":
        return start.get("checkpoint") == completed["checkpoint"] and "transfer" not in start
    transfer = start.get("transfer", {})
    return (
        "checkpoint" not in start
        and transfer.get("directory") == source["transfer_dir"]
        and transfer.get("descriptor_sha256") == source["descriptor_sha256"]
        and transfer.get("descriptor", {}).get("transfer_id") == source["transfer_id"]
    )


def optimizer_transfer(row):
    if row is None:
        return False
    if row["event"] == "trainer_broadcast":
        return True
    descriptor = row["payload"]["transfer"]["descriptor"]
    return descriptor["update_kind"] == "optimizer_update" and descriptor["optimizer_steps_completed"] > 0


def verify_transfers(rows, *, observation_id=None):
    """Join exact owned receivers and actual optimizer counts to immutable sender completions."""
    transfers = {}
    initialized = {}
    for row in rows:
        if row["event"] == "request_consistency_transport_initialized":
            binding = row["payload"]["binding"]
            engine = binding["engine_id"]
            _need(
                engine not in initialized and binding["complete"] is True, "Duplicate or incomplete NCCL initialization"
            )
            initialized[engine] = binding
    receiver_rows = [
        r
        for r in rows
        if r["event"] == "worker_load_completed" and weight_source(r["payload"], observed=True)["transport"] == "nccl"
    ]
    claimed = set()
    for row in rows:
        if row["event"] != "trainer_transfer":
            continue
        payload = row["payload"]
        transfer = payload["transfer"]
        launch = observation_id or row["observation_id"]
        _need(row["observation_id"] == launch, "NCCL sender belongs to another observation launch")
        live = load_transfer(transfer["directory"], observation_id=launch)
        _need(live == transfer, "Retained NCCL descriptor changed")
        descriptor = transfer["descriptor"]
        identity = descriptor["transfer_id"]
        _need(identity not in transfers, "Duplicate native trainer transfer")
        record, raw = _read_record(Path(transfer["directory"]) / "sender-completed.json")
        _need(
            record == payload["completion"] and hashlib.sha256(raw).hexdigest() == payload["sender_receipt"],
            "NCCL sender completion differs from its durable receipt",
        )
        _need(
            record["descriptor"] == descriptor
            and record["descriptor_sha256"] == transfer["descriptor_sha256"]
            and record["stream"]["schema_sha256"] == descriptor["schema_sha256"]
            and record["stream"]["frames"] == descriptor["frame_count"]
            and payload["step"] == descriptor["step"]
            and payload["run_directory"] == descriptor["run_directory"]
            and (row["host"], row["pid"]) == (descriptor["sender"]["host"], descriptor["sender"]["pid"]),
            "NCCL sender descriptor/stream binding differs",
        )
        completed_optimizers = [
            r
            for r in rows
            if r["event"] == "prepared_trainer_optimizer_step"
            and (r["host"], r["pid"]) == (row["host"], row["pid"])
            and r["sequence"] < row["sequence"]
        ]
        _need(
            len(completed_optimizers) == descriptor["optimizer_steps_completed"],
            "NCCL transfer count differs from actual completed optimizer observations",
        )
        roster = _roster(transfer)
        _need(roster == record["receivers"] and roster is not None, "NCCL completed readiness roster differs")
        _need(
            {r["engine_id"] for r in roster} == initialized.keys(),
            "NCCL transfer does not cover the owned engine roster",
        )
        selected = [r for r in receiver_rows if r["payload"]["weight_source"]["transfer_id"] == identity]
        _need(len(selected) == len(roster), "NCCL transfer has missing or duplicate receivers")
        for ready in roster:
            binding = initialized[ready["engine_id"]]
            matches = [r for r in selected if r["payload"]["nccl_rank"] == ready["nccl_rank"]]
            _need(len(matches) == 1, "NCCL receiver rank did not complete exactly once")
            received = matches[0]
            state = received["payload"]
            expected_source = receiver_completed(transfer, record["stream"], ready, 1)
            _need(
                binding["nccl_rank"] == ready["nccl_rank"]
                and binding["inference_world_size"] == descriptor["receiver_count"]
                and (binding["host"], binding["pid"]) == (ready["host"], ready["pid"])
                and (received["host"], received["pid"]) == (ready["host"], ready["pid"])
                and state["engine_id"] == ready["engine_id"]
                and state["nonce"] == ready["reload_id"]
                and state["generation"] == ready["expected_generation"] + 1
                and state["stream"] == record["stream"]
                and weight_source(state, observed=True) == expected_source,
                "NCCL received stream does not join its owned rank and sender completion",
            )
            claimed.add(received["receipt"])
        transfers[identity] = row
    _need(claimed == {r["receipt"] for r in receiver_rows}, "Orphan NCCL receiver completion")
    _need(bool(transfers) == bool(initialized), "NCCL initialized roster lacks completed transfers")
    return transfers
