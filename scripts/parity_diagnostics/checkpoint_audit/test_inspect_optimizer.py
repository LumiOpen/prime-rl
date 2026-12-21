"""Real tiny CPU DCP files exercise the scalar reader and its refusal paths."""

import tomllib

import pytest
import tomli_w
import torch
from inspect_optimizer import inspect
from torch.distributed.checkpoint import save
from torch.distributed.checkpoint.state_dict import get_state_dict


def checkpoint(tmp_path, change=lambda state: None):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-7)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=7, eta_min=1.5e-7)
    for _ in range(7):
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
    weights, optimizers = get_state_dict(model, [optimizer])
    state = {
        "app": {
            "model": weights,
            "optimizers": optimizers,
            "scheduler": scheduler.state_dict(),
            "progress": {"step": 7},
        }
    }
    change(state)
    target = tmp_path / "checkpoints" / "step_7" / "trainer"
    save(state, checkpoint_id=target)
    config = tmp_path / "rl.toml"
    config.write_text("""max_steps = 7
[trainer]
max_steps = 7
[trainer.optim]
type = "adamw"
lr = 4e-7
[trainer.ckpt]
weights_only = false
[trainer.scheduler]
type = "cosine"
warmup_steps = 0
min_lr = 1.5e-7
""")
    return target, config


@pytest.mark.parametrize("standalone", [False, True])
def test_seven_actual_cpu_updates_and_no_model_tensor_read(tmp_path, standalone):
    target, config = checkpoint(tmp_path)
    if standalone:
        document = tomllib.loads(config.read_text())["trainer"]
        document["model"] = {"impl": "hf"}
        config.write_text(tomli_w.dumps(document))
    report = inspect(target, config)
    assert report["all_optimizer_counters_equal"] == 7
    assert report["optimizer_counter_count"] == 2
    assert report["all_declared_optimizer_parameters_covered"] is True
    assert report["full_checkpoint_stable_marker_present"] is False
    assert not any(row["key"].startswith("app.model.") for row in report["records"])
    assert report["classification"] == "UNQUALIFIED_DIAGNOSTIC"
    assert report["release_eligible"] is report["descendant_reuse_allowed"] is False


@pytest.mark.parametrize("value", [6.0, 8.0, float("nan"), float("inf"), torch.tensor([7.0, 7.0])])
def test_partial_nonfinite_and_nonscalar_counter_refused(tmp_path, value):
    def change(state):
        state["app"]["optimizers"]["state"]["weight"]["step"] = torch.as_tensor(value)

    target, config = checkpoint(tmp_path, change)
    with pytest.raises(ValueError, match="counter"):
        inspect(target, config)


@pytest.mark.parametrize(
    "fault", ["counter_missing", "extra_counter", "member_missing", "duplicated_member", "scheduler", "progress"]
)
def test_inconsistent_saved_state_refused(tmp_path, fault):
    def change(state):
        app = state["app"]
        optimizers = app["optimizers"]
        if fault == "counter_missing":
            del optimizers["state"]["bias"]["step"]
        elif fault == "extra_counter":
            optimizers["state"]["foreign"] = {"step": torch.tensor(7.0)}
        elif fault == "member_missing":
            optimizers["param_groups"][0]["params"].remove("bias")
        elif fault == "duplicated_member":
            optimizers["param_groups"][0]["params"].append("bias")
        elif fault == "scheduler":
            app["scheduler"]["last_epoch"] = 6
        elif fault == "progress":
            app["progress"]["step"] = 6

    target, config = checkpoint(tmp_path, change)
    with pytest.raises(ValueError):
        inspect(target, config)


@pytest.mark.parametrize("fault", ["missing_shard", "partial_shard", "missing_metadata"])
def test_incomplete_checkpoint_refused(tmp_path, fault):
    target, config = checkpoint(tmp_path)
    if fault == "missing_metadata":
        (target / ".metadata").unlink()
    else:
        shard = next(target.glob("*.distcp"))
        if fault == "missing_shard":
            shard.unlink()
        else:
            with shard.open("r+b") as stream:
                stream.truncate(shard.stat().st_size - 1)
    with pytest.raises((ValueError, FileNotFoundError)):
        inspect(target, config)
