import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.distributed.checkpoint import load, save
from torch.distributed.checkpoint._nested_dict import flatten_state_dict
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.tensor import Shard, distribute_tensor, init_device_mesh

from prime_rl.utils import checkpoint_observation as observation


@dataclass
class SavedProgress:
    step: int = 2
    total_tokens: int = 17
    total_samples: int = 3


def trained_state():
    torch.manual_seed(11)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    for _ in range(2):
        model(torch.ones(1, 3)).sum().backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
    progress = SavedProgress()
    state, optim = get_state_dict(model, [optimizer])
    return (
        model,
        optimizer,
        scheduler,
        progress,
        {
            "app": {
                "model": state,
                "optimizers": optim,
                "scheduler": scheduler.state_dict(),
                "progress": asdict(progress),
            }
        },
    )


@pytest.fixture
def prepared(tmp_path):
    model, optimizer, scheduler, progress, state = trained_state()
    checkpoint = tmp_path / "checkpoint"
    save(state, checkpoint_id=checkpoint, no_dist=True)
    orch = tmp_path / "progress.pt"
    torch.save({"progress": SavedProgress(step=3)}, orch)
    output, receipts = tmp_path / "plan.json", tmp_path / "receipts"
    pin = observation.build_plan(checkpoint, orch, output, receipts, "fresh-launch", 1, 2, 3, tmp_path, tmp_path)
    plan = observation.read_json(output)
    plan["plan_sha256"] = pin["sha256"]
    return model, optimizer, scheduler, progress, state, output, plan


def test_real_dcp_plan_matches_trained_model_optimizer_scheduler_progress(prepared):
    model, optimizer, _, _, state, _, plan = prepared
    observation.require_populated_adamw(model, optimizer)
    flat, _ = flatten_state_dict(state)
    result = observation.compare_state(flat, plan["trainer_state"])
    assert set(result) == set(flat)
    assert any(name.endswith("exp_avg") for name in result)
    assert result["app.progress.step"] == {"type": "int", "value": 2}


@pytest.mark.parametrize(
    "key", ["app.model.weight", "app.optimizers.state.weight.exp_avg", "app.optimizers.state.weight.step"]
)
def test_wrong_loaded_model_moment_or_counter_fails(prepared, key):
    *_, state, _, plan = prepared
    flat, _ = flatten_state_dict(state)
    flat[key] = flat[key] + 1
    with pytest.raises(ValueError, match="Loaded tensor differs"):
        observation.compare_state(flat, plan["trainer_state"])


@pytest.mark.parametrize("key", ["app.progress.total_tokens", "app.scheduler.last_epoch"])
def test_loaded_progress_and_scheduler_must_match_exact_saved_values(prepared, key):
    *_, state, _, plan = prepared
    flat, _ = flatten_state_dict(state)
    flat[key] += 1
    with pytest.raises(ValueError, match="Loaded scalar differs"):
        observation.compare_state(flat, plan["trainer_state"])


def test_uninitialized_optimizer_is_rejected_before_get_state_dict_can_populate_it():
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    with pytest.raises(ValueError, match="Optimizer restoration missing"):
        observation.require_populated_adamw(model, optimizer)
    assert not optimizer.state


def test_partial_adamw_restoration_is_rejected():
    model, optimizer, *_ = trained_state()
    del optimizer.state[model.weight]["exp_avg_sq"]
    with pytest.raises(ValueError, match="Incomplete"):
        observation.require_populated_adamw(model, optimizer)


def test_observation_is_opt_in_and_pin_is_required(prepared, monkeypatch):
    *_, output, plan = prepared
    monkeypatch.delenv(observation.PLAN_ENV, raising=False)
    monkeypatch.delenv(observation.PIN_ENV, raising=False)
    assert observation.active_plan("unused", None) is None
    monkeypatch.setenv(observation.PLAN_ENV, str(output))
    with pytest.raises(ValueError, match="both plan path and SHA256"):
        observation.active_plan(plan["trainer_checkpoint"], 2)
    monkeypatch.setenv(observation.PIN_ENV, plan["plan_sha256"])
    assert observation.active_plan(plan["trainer_checkpoint"], 2)["launch_id"] == "fresh-launch"
    with pytest.raises(ValueError, match="resume step"):
        observation.active_plan(plan["trainer_checkpoint"], 3)
    with pytest.raises(ValueError, match="checkpoint path"):
        observation.active_plan(output.parent / "other", 2)
    monkeypatch.setenv(observation.PIN_ENV, "0" * 64)
    with pytest.raises(ValueError, match="pin mismatch"):
        observation.active_plan(plan["trainer_checkpoint"], 2)


def test_missing_rank_prevents_gate_and_failed_rank_rejects_immediately(prepared):
    *_, state, _, plan = prepared
    flat, _ = flatten_state_dict(state)
    observed = observation.compare_state(flat, plan["trainer_state"])
    observation.write_receipt(plan, "trainer-rank-0", {"status": "matched", "observed": observed})
    assert observation.verify_receipts(plan) is None
    observation.write_receipt(plan, "orchestrator", {"status": "failed", "error": "injected failed Progress load"})
    with pytest.raises(ValueError, match="injected failed Progress load"):
        observation.verify_receipts(plan)


def test_stale_launch_and_duplicate_receipts_cannot_pass(prepared):
    *_, plan = prepared
    stale = {**plan, "launch_id": "old-launch"}
    observation.write_receipt(stale, "trainer-rank-0", {"status": "matched", "observed": {}})
    with pytest.raises(ValueError, match="Stale/wrong receipt"):
        observation.verify_receipts(plan)
    with pytest.raises(FileExistsError):
        observation.write_receipt(plan, "trainer-rank-0", {"status": "matched"})


def test_receipt_gate_requires_complete_saved_chunk_coverage(prepared):
    *_, state, _, plan = prepared
    flat, _ = flatten_state_dict(state)
    observed = observation.compare_state(flat, plan["trainer_state"])
    observed["app.model.weight"]["offsets"] = [1, 0]
    observation.write_receipt(plan, "trainer-rank-0", {"status": "matched", "observed": observed})
    observation.write_receipt(plan, "orchestrator", {"status": "matched", "observed": plan["orchestrator_progress"]})
    with pytest.raises(ValueError, match="Rank coverage differs"):
        observation.verify_receipts(plan)


def test_gate_timeout_does_not_allow_missing_roles(prepared):
    *_, plan = prepared
    plan = {**plan, "timeout_seconds": 0.001}
    with pytest.raises(TimeoutError, match="Missing checkpoint load"):
        observation.wait_for_receipts(plan)


def test_plan_paths_must_be_fresh(prepared):
    *_, output, plan = prepared
    with pytest.raises(ValueError, match="must be fresh"):
        observation.build_plan(
            plan["trainer_checkpoint"],
            plan["orchestrator_checkpoint"],
            output,
            plan["receipts"],
            "different-launch",
            1,
            2,
            3,
            output.parent,
            output.parent,
        )


@pytest.mark.parametrize("which", ["trainer", "orchestrator"])
def test_mislabeled_or_mismatched_checkpoint_steps_are_rejected(prepared, which):
    *_, output, plan = prepared
    selected_step = 3 if which == "trainer" else 2
    if which == "orchestrator":
        torch.save({"progress": SavedProgress(step=2)}, plan["orchestrator_checkpoint"])
    with pytest.raises(ValueError, match=f"Saved {which} .*step differs"):
        observation.build_plan(
            plan["trainer_checkpoint"],
            plan["orchestrator_checkpoint"],
            output.parent / "other-plan.json",
            output.parent / "other-receipts",
            "new-launch",
            1,
            selected_step,
            3,
            output.parent,
            output.parent,
        )


def test_scalar_types_and_float_values_are_not_coerced():
    assert observation.scalar_value(1) != observation.scalar_value(True)
    assert observation.scalar_value(1) != observation.scalar_value(1.0)
    assert observation.scalar_value([1, 2]) != observation.scalar_value((1, 2))
    with pytest.raises(ValueError, match="Nonfinite"):
        observation.scalar_value(float("nan"))


def distributed_observer_worker(rank, directory, corrupt):
    directory = Path(directory)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{directory}/rendezvous", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        mesh = init_device_mesh("cpu", (2,))
        model = torch.nn.Linear(3, 4)
        model.weight = torch.nn.Parameter(distribute_tensor(torch.arange(12.0).reshape(4, 3), mesh, [Shard(0)]))
        model.bias = torch.nn.Parameter(distribute_tensor(torch.arange(4.0), mesh, [Shard(0)]))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
        for _ in range(2):
            for parameter in model.parameters():
                parameter.grad = torch.ones_like(parameter)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        model_state, optim_state = get_state_dict(model, [optimizer])
        state = {
            "app": {
                "model": model_state,
                "optimizers": optim_state,
                "scheduler": scheduler.state_dict(),
                "progress": asdict(SavedProgress()),
            }
        }
        checkpoint, orch, plan_path = directory / "checkpoint", directory / "progress.pt", directory / "plan.json"
        save(state, checkpoint_id=checkpoint)
        if rank == 0:
            torch.save({"progress": SavedProgress(step=3)}, orch)
            observation.build_plan(
                checkpoint, orch, plan_path, directory / "receipts", "two-cpu-ranks", 2, 2, 10, directory, directory
            )
        dist.barrier()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        optimizer.state.clear()
        model_state, optim_state = get_state_dict(model, [optimizer])
        restored = {
            "app": {
                "model": model_state,
                "optimizers": optim_state,
                "scheduler": scheduler.state_dict(),
                "progress": asdict(SavedProgress(step=0)),
            }
        }
        load(restored, checkpoint_id=checkpoint)
        restored = restored["app"]
        set_state_dict(model, [optimizer], model_state_dict=restored["model"], optim_state_dict=restored["optimizers"])
        scheduler.load_state_dict(restored["scheduler"])
        progress = SavedProgress(**restored["progress"])
        os.environ[observation.PLAN_ENV] = str(plan_path)
        os.environ[observation.PIN_ENV] = observation.pin(plan_path)["sha256"]
        if corrupt and rank == 1:
            optimizer.state[model.weight]["exp_avg"].to_local().add_(1)
        with ThreadPoolExecutor(max_workers=1) as pool:
            orchestrator = (
                pool.submit(observation.observe_orchestrator_load, SavedProgress(step=3), orch, 2, directory)
                if rank == 0
                else None
            )
            error = None
            try:
                observation.observe_trainer_load(model, optimizer, scheduler, progress, checkpoint, 2, directory)
            except ValueError as failure:
                error = str(failure)
            if orchestrator is not None:
                if corrupt:
                    with pytest.raises(ValueError):
                        orchestrator.result(timeout=15)
                else:
                    orchestrator.result(timeout=15)
            if corrupt:
                assert error is not None
            else:
                assert error is None
                assert progress.step == 2
                # This marker is reachable only after every restored-state receipt matches.
                (directory / f"update-permitted-rank-{rank}").write_text("gate passed\n")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("corrupt", [False, True])
def test_two_cpu_rank_sharded_dcp_restore_and_all_role_gate(tmp_path, corrupt):
    torch.multiprocessing.spawn(distributed_observer_worker, args=(str(tmp_path), corrupt), nprocs=2, join=True)
    assert len(list(tmp_path.glob("update-permitted-rank-*"))) == (0 if corrupt else 2)
    receipts = [json.loads(path.read_text()) for path in (tmp_path / "receipts").glob("*.json")]
    assert len(receipts) == 3
    assert any(row["status"] == "failed" for row in receipts) is corrupt
