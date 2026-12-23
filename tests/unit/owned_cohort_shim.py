"""CPU-only serving/screen fixtures; never numerical or GPU qualification."""

import json
import os
import sys
import time
import tomllib
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from prime_rl.utils.rl_observation import emit


def visibility():
    keys = {"CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"}
    return {key: value for key, value in os.environ.items() if key in keys or key.startswith("PRIME_RL_OBSERVATION_")}


def main():
    output, name, fault = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    if name == "screen":
        (output / "screen").mkdir()
        (output / "screen" / "visible.json").write_text(json.dumps(visibility()))
        if fault == "timeout":
            time.sleep(60)
        if fault == "signal":
            import signal

            os.kill(os.getppid(), signal.SIGTERM)
            time.sleep(60)
        if fault == "drift":
            with (output / "inference-0.toml").open("a") as stream:
                stream.write("\n# Changed during screen\n")
        result = {"status": "rejected" if fault == "rejected" else "passed", "cleanup_completed": fault != "closure"}
        (output / "screen/result.json").write_text(json.dumps(result))
        sys.exit(2 if fault == "rejected" else 0)
    config = tomllib.loads((output / (name + ".toml")).read_text())
    if fault == "service_exit" and name == "inference-0":
        sys.exit(17)
    engine = str(uuid.uuid4())
    if name != "judge":
        emit("request_consistency_initialized", engine_id=engine)
    (output / (name + ".visible.json")).write_text(json.dumps(visibility()))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            body = (
                {"data": [{"id": config["model"]["name"]}]}
                if self.path == "/v1/models"
                else {"mode": "request_drain", "state": "open", "engine_id": engine}
            )
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *_):
            pass

    HTTPServer(("127.0.0.1", config["server"]["port"]), Handler).serve_forever()


if __name__ == "__main__":
    main()
