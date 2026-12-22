"""Real gloo/DCP and exact native checkpoint methods, without GPU-only imports.

AppState, CheckpointManager and scheduler functions are AST-selected unchanged.
Distributed cases use a CPU tensor-parallel DTensor fixture, not GPU FSDP.
"""

import ast
import bisect
import gc
import json
import os
import random
import socket
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_model_state_dict, set_state_dict
from torch.distributed.checkpoint.state_dict_loader import load as dcp_load
from torch.distributed.checkpoint.state_dict_saver import save as dcp_save
from torch.distributed.checkpoint.stateful import Stateful

from prime_rl.configs.trainer import CheckpointConfig
from prime_rl.trainer.runs import Progress
from prime_rl.trainer.world import get_world
from prime_rl.utils import checkpoint_recovery as recovery
from prime_rl.utils import rl_observation as observation
from prime_rl.utils.logger import get_logger
from prime_rl.utils.pathing import get_all_ckpt_steps, get_ckpt_dir, get_step_path


def manager_class():
    path = Path(__file__).parents[2] / "src/prime_rl/trainer/ckpt.py"
    nodes = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name in {"AppState", "CheckpointManager"}
    ]
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
        type_ignores=[],
    )
    namespace = dict(
        bisect=bisect,
        gc=gc,
        time=time,
        asdict=asdict,
        Path=Path,
        torch=torch,
        nn=nn,
        Stateful=Stateful,
        Progress=Progress,
        get_world=get_world,
        get_logger=get_logger,
        get_all_ckpt_steps=get_all_ckpt_steps,
        get_ckpt_dir=get_ckpt_dir,
        get_step_path=get_step_path,
        dcp_save=dcp_save,
        dcp_load=dcp_load,
        get_state_dict=get_state_dict,
        set_model_state_dict=set_model_state_dict,
        set_state_dict=set_state_dict,
        CPUOffloadOptimizer=type("UnavailableCPUOffloadOptimizer", (), {}),
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace["CheckpointManager"]


def init(seed, config):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.distributed.get_world_size() > 1:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

        mesh = init_device_mesh("cpu", (torch.distributed.get_world_size(),))
        model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
        model = parallelize_module(model, mesh, {"0": ColwiseParallel(), "2": RowwiseParallel()})
        local_seed = seed + 1009 * torch.distributed.get_rank()
        random.seed(local_seed)
        np.random.seed(local_seed)
        torch.manual_seed(local_seed)
    else:
        model = nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.optim.lr)
    path = Path(__file__).parents[2] / "src/prime_rl/trainer/scheduler.py"
    nodes = [node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef)]
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
        type_ignores=[],
    )
    namespace = {
        **vars(torch.optim.lr_scheduler),
        "CPUOffloadOptimizer": type("UnavailableCPUOffloadOptimizer", (), {}),
    }
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    scheduler = namespace["setup_scheduler"](optimizer, config.scheduler, config.max_steps, config.optim.lr)
    return model, optimizer, scheduler, Progress()


def update(model, optimizer, scheduler, progress, step):
    x = torch.rand(2, 8 if isinstance(model, nn.Sequential) else 3) * (random.random() + float(np.random.random()))
    if torch.distributed.get_world_size() > 1:
        torch.distributed.broadcast(x, 0)
    optimizer.zero_grad()
    model(x).square().mean().backward()
    optimizer.step()
    scheduler.step()
    progress.step = step
    progress.total_tokens += 6 + torch.distributed.get_rank()
    progress.total_samples += 2 + torch.distributed.get_rank()


def state(model, optimizer, scheduler, progress):
    from torch.distributed.tensor import DTensor

    def local(value):
        if isinstance(value, DTensor):
            return value.to_local().clone()
        if isinstance(value, dict):
            return {key: local(item) for key, item in value.items()}
        if isinstance(value, list):
            return [local(item) for item in value]
        return value

    return local(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "progress": asdict(progress),
            "rng": recovery.rng_digest(recovery.capture_rng("cpu")),
        }
    )


def main():
    directory, stage = Path(sys.argv[1]), sys.argv[2]
    import tomllib

    from prime_rl.configs.trainer import TrainerConfig

    config = TrainerConfig.model_validate(tomllib.loads((directory / "trainer.toml").read_text()))
    os.environ[recovery.ENV] = json.dumps(observation.file_identity(directory / "recovery.json"))
    os.environ[observation.ENV] = str(directory / "observations")
    report = json.loads((directory / "run-completion.json").read_text())
    os.environ[observation.ID_ENV] = report["observation_id"]
    socket.gethostname = lambda: os.environ.get("SLURMD_NODENAME", "cpu-trainer")
    torch.set_num_threads(1)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        torch.distributed.init_process_group("gloo")
    else:
        torch.distributed.init_process_group(
            "gloo", init_method="file://" + str(directory / "gloo"), rank=0, world_size=1
        )
    rank, world_size = torch.distributed.get_rank(), torch.distributed.get_world_size()
    suffix = "" if world_size == 1 else f"-rank-{rank}"
    try:
        configured = recovery.context(config, "trainer")
        checkpoint_step = config.ckpt.interval
        manager = manager_class()(config.output_dir, CheckpointConfig(resume_step=None))
        model, optimizer, scheduler, progress = init(14 if stage == "save" else 99, config)
        if stage == "save":
            for step in range(1, checkpoint_step + 1):
                update(model, optimizer, scheduler, progress, step)
            manager.save(checkpoint_step, model, [optimizer], scheduler, progress, recovery=configured)
            try:
                manager.save(checkpoint_step, model, [optimizer], scheduler, progress, recovery=configured)
            except FileExistsError:
                pass
            else:
                raise AssertionError("Recovery trainer save replaced an existing checkpoint")
            for step in range(checkpoint_step + 1, config.max_steps + 1):
                update(model, optimizer, scheduler, progress, step)
            torch.save(state(model, optimizer, scheduler, progress), directory / f"control-state{suffix}.pt")
        else:
            from prime_rl.configs.orchestrator import OrchestratorConfig
            from prime_rl.trainer.runs import MultiRunManager

            orchestrator = OrchestratorConfig.model_validate(
                tomllib.loads((directory / "orchestrator.toml").read_text())
            )
            # Exercise real run-discovery state without GPU/LoRA hook setup.
            runs = object.__new__(MultiRunManager)
            runs.id_2_idx, runs.idx_2_id, runs.progress, runs.config = {}, {}, {}, {}
            runs.unused_idxs = {0}
            runs._create_run_data("run_default", 0, orchestrator)
            assert runs.progress[0].step == checkpoint_step + 1
            retained = configured["document"]["restore"]
            manager.load_from_path(
                Path(retained["trainer"]["artifact"]["inventory"]["directory"]), model, [optimizer], scheduler, progress
            )
            load = recovery.trainer_loaded(configured, optimizer, scheduler, progress)
            assert load["kind"] == "native_trainer_restored_checkpoint" and load["checkpoint_step"] == checkpoint_step
            assert progress.step == scheduler.last_epoch == checkpoint_step
            random.random(), np.random.random(), torch.rand(9)
            recovery.restore_trainer_rng(configured, "cpu")
            for step in range(checkpoint_step + 1, config.max_steps + 1):
                update(model, optimizer, scheduler, progress, step)
                observation.emit("prepared_trainer_optimizer_step", rank=rank, world_size=world_size, step=step)
            torch.save(state(model, optimizer, scheduler, progress), directory / f"restored-state{suffix}.pt")
        (directory / (stage + f"-process{suffix}.json")).write_text(
            json.dumps({"pid": os.getpid(), "status": "passed"})
        )
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
