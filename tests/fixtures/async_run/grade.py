"""Grade a completed CPU sandbox through the actual native CLI and receipts."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sandbox", type=Path, required=True)
    sandbox = parser.parse_args().sandbox.resolve()
    checks = {}
    for name, expected in (("success", "completed"), ("failed", "failed"), ("resumed", "completed")):
        report = json.loads((sandbox / name / "output/operator/result.json").read_text())
        require(report["status"] == expected and report["qualification"] is False, f"Wrong outcome: {name}")
        require(report["simulation"] is True, f"Missing simulation identity: {name}")
        require(report["cleanup_completed"] is True, f"Missing owned cleanup: {name}")
        require(all(row["simulation"] is True for row in report["processes"]), "Role simulation identity missing")
        audit = subprocess.run(
            [str(sandbox / "fixture-cli"), "audit", "--prepared", str(sandbox / name / "prepared")],
            text=True,
            capture_output=True,
            timeout=60,
        )
        require((audit.returncode == 0) == (name != "failed"), f"Wrong audit outcome: {name}")
        if name != "failed":
            require(json.loads(audit.stdout)["simulation"] is True, "Audit simulation identity missing")
            require(
                report["completion"]["optimizer_steps"] == ([3, 4] if name == "resumed" else [1, 2, 3, 4]),
                "Wrong optimizer updates",
            )
        if name == "resumed":
            loaded = report["completion"]["loaded_state"]
            require(
                set(loaded["files"]) == {"orchestrator", *(f"trainer-rank-{rank}" for rank in range(4))},
                "Five loaded-state receipt files required",
            )
            for role, expected_pin in loaded["files"].items():
                path = sandbox / "resumed/prepared/load-receipts" / f"{role}.json"
                data = path.read_bytes()
                require(
                    {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()} == expected_pin,
                    "Loaded-state receipt pin changed",
                )
                require(json.loads(data)["simulation"] is True, "Loaded-state simulation identity missing")
        checks[name] = {"status": expected, "audit_exit": audit.returncode, "owned_cleanup": True}
    refused = sandbox / "unsupported-failed-parent"
    require(not refused.exists(), "Unsupported recovery attempt already exists")
    recovery = subprocess.run(
        [str(sandbox / "fixture-cli"), "resume", "--from", str(sandbox / "failed/prepared"), "--output", str(refused)],
        text=True,
        capture_output=True,
        timeout=60,
    )
    require(recovery.returncode != 0 and not refused.exists(), "Incomplete-parent recovery was not refused")
    checks["incomplete_parent_recovery"] = {"refused": True, "exit": recovery.returncode}
    print(
        json.dumps(
            {
                "status": "passed",
                "qualification": False,
                "simulation": True,
                "scope": "CPU workflow rehearsal; model/template/transfer work simulated",
                "checks": checks,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
