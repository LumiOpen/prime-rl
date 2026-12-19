"""Native children retain the selected Python interpreter instead of PATH wrappers."""

import json
import subprocess
import sys

from prime_rl.utils.native_command import module_command


def test_module_child_ignores_foreign_console_scripts(tmp_path, monkeypatch):
    fake = tmp_path / "python"
    fake.write_text("#!/bin/sh\nexit 77\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    command = module_command("json.tool", "--compact")
    assert command[:3] == [sys.executable, "-m", "json.tool"]
    result = subprocess.run(command, input='{"same_interpreter": true}', text=True, capture_output=True, check=True)
    assert json.loads(result.stdout) == {"same_interpreter": True}
