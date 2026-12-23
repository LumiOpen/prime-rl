"""Artifact checks for the bounded four-update native stock diagnostic."""

import json
from pathlib import Path

from prime_rl.utils import async_checkpoint_lifecycle as lifecycle
from prime_rl.utils.checkpoint_observation import need, pin


def collect_completion(configs, output, processes):
    trainer = configs["trainer"]["config"].output_dir
    logs = {role: (Path(output) / f"{role}.log").read_text(errors="replace") for role in configs}
    steps = lifecycle.optimizer_steps(logs["trainer"])
    need(steps == [1, 2, 3, 4], "Native trainer did not report exactly four optimizer updates")
    need("RL trainer finished!" in logs["trainer"], "Missing native trainer terminal marker")
    lifecycle.orchestrator_terminal(logs["orchestrator"])
    reloads = lifecycle.reload_events(logs["orchestrator"])
    need({event["version"] for event in reloads} >= {1, 2}, "Missing two completed native policy reloads")
    exports = {}
    for step in steps:
        directories = list(trainer.glob(f"**/token_exports/step_{step}"))
        need(
            len(directories) == 1 and (directories[0] / "STABLE").is_file(),
            f"Missing unique stable token exports for step {step}",
        )
        files = sorted(directories[0].glob("rank_*.jsonl"))
        need(
            {path.name for path in files} == {f"rank_{rank}.jsonl" for rank in range(4)},
            "Missing trainer-rank token exports",
        )
        need(all(path.stat().st_size for path in files), "Empty trainer-rank token export")
        exports[str(step)] = {str(path): pin(path) for path in files}
    checkpoint, weights = trainer / "checkpoints/step_4", trainer / "weights/step_4"
    dcp = lifecycle.validate_dcp_checkpoint(checkpoint / "trainer")
    need(
        (weights / "STABLE").is_file() and (weights / "config.json").is_file() and list(weights.glob("*.safetensors")),
        "Missing stable final HF export",
    )
    traces = sorted((trainer / "run_default/rollouts").glob("step_*/train/*/traces.jsonl"))
    need(traces, "Missing native rollout traces")
    for path in traces:
        need(path.stat().st_size > 0, "Empty rollout trace")
        with path.open() as stream:
            for line in stream:
                need(type(json.loads(line)) is dict, "Malformed rollout trace record")
    return {
        "optimizer_steps": steps,
        "reloads": reloads,
        "token_exports": exports,
        "optimizer_checkpoint": {
            "path": str(checkpoint),
            "files": lifecycle.tree_pin(checkpoint),
            "completion_evidence": dcp,
        },
        "hf_weight_export": {"path": str(weights), "files": lifecycle.tree_pin(weights)},
        "rollout_traces": {str(path): pin(path) for path in traces},
        "qualification": False,
        "reload_scope": "Native watcher completion for both policy servers; no per-token policy identity or numerical qualification.",
    }


def validate_terminal(report, expected_plan, completion):
    need(
        report["status"] == "completed" and report["cleanup_completed"] is True,
        "Run has not completed with owned cleanup",
    )
    need(report["qualification"] is False and report["prepared_plan"] == expected_plan, "Wrong prepared run identity")
    need(report["completion"] == completion, "Retained completion artifacts changed")
    exits = lifecycle.completed_exit_receipts(report)
    need(exits == report["accepted_exit_receipts"], "Terminal exit receipts changed")
    return exits
