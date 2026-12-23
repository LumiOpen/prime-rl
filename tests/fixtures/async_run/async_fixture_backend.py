"""Simulated model work; real CPU DCP/observer and process lifecycle exercise."""

import json
import os
import sys
import time
import tomllib
import urllib.request
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


@dataclass
class SavedProgress:
    step: int = 1
    total_tokens: int = 0
    total_samples: int = 0


def freeze(directory):
    for path in directory.iterdir():
        if path.is_file():
            path.chmod(0o444)
    directory.chmod(0o555)


def policy(config):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"data": [{"id": config["model"]["name"]}], "simulation": True}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    HTTPServer(("127.0.0.1", config["server"]["port"]), Handler).serve_forever()


def trainer(config):
    import torch
    import torch.distributed as dist
    from torch.distributed.checkpoint import load, save
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    from prime_rl.utils import checkpoint_observation as observation

    dist.init_process_group("gloo")
    torch.set_num_threads(1)
    torch.manual_seed(11)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    progress = SavedProgress()
    output = Path(config["output_dir"])

    def update():
        model(torch.ones(1, 3)).sum().backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    def state():
        model_state, optimizer_state = get_state_dict(model, [optimizer])
        return {
            "app": {
                "model": model_state,
                "optimizers": optimizer_state,
                "scheduler": scheduler.state_dict(),
                "progress": asdict(progress),
            }
        }

    selected = config["ckpt"].get("resume_step")
    selected = None if selected in (None, "None") else selected
    if selected is not None:
        update()
        restored = state()
        checkpoint = output / f"checkpoints/step_{selected}/trainer"
        load(restored, checkpoint_id=checkpoint)
        app = restored["app"]
        set_state_dict(model, [optimizer], model_state_dict=app["model"], optim_state_dict=app["optimizers"])
        scheduler.load_state_dict(app["scheduler"])
        progress = SavedProgress(**app["progress"])
        observation.observe_trainer_load(model, optimizer, scheduler, progress, checkpoint, selected, output)
        print("Broadcasting startup policy weights (v2) ...", flush=True)
    if os.environ.get("ASYNC_CPU_FIXTURE_FAIL_TRAINER") == "1":
        raise RuntimeError("Intentional CPU fixture trainer failure; no GPU work")
    for step in range(1 if selected is None else selected + 1, 5):
        update()
        progress.step = step
        progress.total_tokens += 2
        progress.total_samples += 1
        exports = output / f"run_default/token_exports/step_{step}"
        exports.mkdir(parents=True, exist_ok=True)
        (exports / f"rank_{dist.get_rank()}.jsonl").write_text(
            json.dumps({"simulation": True, "token_ids": [1, 2]}) + "\n"
        )
        dist.barrier()
        if dist.get_rank() == 0:
            (exports / "STABLE").touch()
        if step in (2, 4):
            checkpoint = output / f"checkpoints/step_{step}/trainer"
            save(state(), checkpoint_id=checkpoint)
            if dist.get_rank() == 0:
                freeze(checkpoint)
        if dist.get_rank() == 0:
            print(f"Step {step} | CPU fixture | Loss 1.0", flush=True)
    if dist.get_rank() == 0:
        weights = output / "weights/step_4"
        weights.mkdir(parents=True)
        (weights / "config.json").write_text('{"simulation": true}\n')
        (weights / "model.safetensors").write_bytes(b"SIMULATED MODEL WORK: artifact-presence fixture only")
        (weights / "STABLE").touch()
        print("RL trainer finished!", flush=True)
    dist.barrier()
    dist.destroy_process_group()


def orchestrator(config):
    import torch

    # A stable importable class is needed by the native checkpoint observer.
    from async_fixture_backend import SavedProgress as Progress

    from prime_rl.utils import checkpoint_observation as observation

    output = Path(config["output_dir"])
    selected = config["ckpt"].get("resume_step")
    selected = None if selected in (None, "None") else selected
    if selected is not None:
        checkpoint = output / f"checkpoints/step_{selected}/orchestrator/progress.pt"
        progress = torch.load(checkpoint, weights_only=False)["progress"]
        print("Resuming orchestrator from checkpoint step 2", flush=True)
        observation.observe_orchestrator_load(progress, checkpoint, selected, output)
        print("Updating policy in-flight to v2", flush=True)
        print("All inference engines paused", flush=True)
        ready = output / "broadcasts/step_2/NCCL_READY"
        ready.parent.mkdir(parents=True)
        ready.touch()
        print(f"Created NCCL_READY marker at {ready}", flush=True)
        for base in config["model"]["client"]["base_url"]:
            request = urllib.request.Request(
                base.removesuffix("/v1") + "/update_weights", data=b"{}", headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(request, timeout=5):
                pass
        print("All inference engines resumed", flush=True)
        print("Starting orchestrator loop (max_steps=4)", flush=True)
    else:
        for version in (1, 2):
            print(f"Updated weights to step {version} in 0.1s", flush=True)
    for step in range(1 if selected is None else selected + 1, 5):
        trace = output / f"rollouts/step_{step}/train/all/traces.jsonl"
        trace.parent.mkdir(parents=True)
        trace.write_text(json.dumps({"simulation": True, "id": f"cpu-fixture-{step}"}) + "\n")
        if step in (2, 4):
            checkpoint = output / f"checkpoints/step_{step}/orchestrator"
            checkpoint.mkdir(parents=True)
            torch.save(
                {"progress": Progress(step=step + 1, total_tokens=2 * step, total_samples=step)},
                checkpoint / "progress.pt",
            )
            freeze(checkpoint)
    deadline = time.monotonic() + 60
    while not (output.parent / "weights/step_4/STABLE").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("CPU fixture trainer did not finish")
        time.sleep(0.1)
    print("Orchestrator step loop done in 1s", flush=True)
    print("Orchestrator finished.", flush=True)


if __name__ == "__main__":
    if os.environ.get("ASYNC_CPU_FIXTURE") != "1":
        raise SystemExit("This backend is a CPU-only test fixture")
    role, path = sys.argv[1:]
    {"trainer": trainer, "orchestrator": orchestrator, "policy": policy}[role](tomllib.loads(Path(path).read_text()))
