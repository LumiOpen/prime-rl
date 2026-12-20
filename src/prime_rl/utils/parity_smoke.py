"""Run bounded native trainer/sampler probes inside an existing GPU allocation.

The site supplies devices and runtime provenance. Native configuration classes,
transport, trainer, and inference server own all framework behavior.
"""

import argparse
import asyncio
import copy
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from contextlib import ExitStack, contextmanager
from pathlib import Path

from prime_rl.utils import parity_capture as capture

TOKENIZER_FILES = {
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def snapshot(source, target, tokenizer=False):
    """Copy an identified inference artifact; never chmod or hardlink shared inputs."""
    source, target = Path(source).resolve(), Path(target)
    selected = sorted(
        p
        for p in source.rglob("*")
        if p.is_file()
        and (
            (p.parent == source and p.name in TOKENIZER_FILES)
            if tokenizer
            else (p.suffix == ".safetensors" or p.name in ("config.json", "model.safetensors.index.json"))
        )
    )
    capture.require(
        (
            (source / "tokenizer_config.json") in selected
            if tokenizer
            else (source / "config.json") in selected and any(p.suffix == ".safetensors" for p in selected)
        ),
        "tokenizer requires tokenizer_config.json; checkpoint requires config and safetensors",
    )
    target.mkdir()
    files = {}
    for member in selected:
        relative = member.relative_to(source)
        before = capture.file_digest(member)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(member, destination)
        capture.require(
            capture.file_digest(destination) == before == capture.file_digest(member),
            "checkpoint changed while preparing snapshot",
        )
        destination.chmod(0o444)
        files[str(relative)] = before
    for directory in sorted((p for p in target.rglob("*") if p.is_dir()), reverse=True):
        directory.chmod(0o555)
    target.chmod(0o555)
    return {"directory": str(target.resolve()), "files": files, "read_only": True}


def build_probes(tokenizer, cases, seq_len, trainer_size, completion_tokens):
    """Pin independently authored text, keeping each native packed bin single-sequence."""
    capture.require(cases and len(cases) % trainer_size == 0, "probe count must be a multiple of trainer ranks")
    capture.require(0 < completion_tokens < seq_len // 2, "completion budget must fit the probe context")
    fixed, rollout, identities = [], [], set()
    for case in cases:
        identity = case["id"]
        capture.require(
            isinstance(identity, str) and identity and identity not in identities, "duplicate or invalid probe id"
        )
        identities.add(identity)
        prompt = tokenizer.encode(case["prompt"], add_special_tokens=False)
        continuation = tokenizer.encode(case["continuation"], add_special_tokens=False)
        capture.require(
            seq_len // 2 < len(prompt)
            and continuation
            and len(prompt) + max(completion_tokens, len(continuation)) <= seq_len,
            "probe prompt must exceed half the context and leave room for both continuations",
        )
        tokens = prompt + continuation
        mask = [False] * len(prompt) + [True] * len(continuation)
        fixed.append({"case_id": identity, "prompt_token_ids": tokens, "loss_mask": mask, "comparison_mask": mask})
        rollout.append({"case_id": identity, "prompt_token_ids": prompt, "mask_policy": "generated_suffix"})
    return fixed, rollout


def validate_devices(devices):
    capture.require(
        devices and all(type(d) is int and d >= 0 for d in devices) and len(set(devices)) == len(devices),
        "device IDs must be distinct nonnegative integers",
    )


def devices_environment(devices):
    validate_devices(devices)
    env = os.environ.copy()
    visible = env.get("ROCR_VISIBLE_DEVICES")
    allowed = visible.split(",") if visible else None
    capture.require(visible is None or bool(visible), "scheduler ROCm visibility is empty")
    if allowed is not None:
        capture.require(max(devices) < len(allowed), "requested logical device lies outside the allocation")
        selected = [allowed[index] for index in devices]
    else:
        selected = list(map(str, devices))
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        if key in env:
            capture.require(
                allowed is not None and env[key] == ",".join(map(str, range(len(allowed)))),
                "conflicting inherited GPU selector: " + key,
            )
            del env[key]
    env["ROCR_VISIBLE_DEVICES"] = ",".join(selected)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def native_configs(request, root, checkpoints):
    import tomli_w

    from prime_rl.configs.inference import InferenceConfig
    from prime_rl.configs.orchestrator import OrchestratorConfig
    from prime_rl.configs.trainer import TrainerConfig
    from prime_rl.utils.config import to_toml_dict

    training = tomllib.loads(Path(request["trainer"]).read_text())
    inference = tomllib.loads(Path(request["inference"]).read_text())
    tokenizer = str(Path(request["tokenizer"]).resolve())
    training.update(max_steps=1, max_concurrent_runs=1, enable_token_export=True, ckpt=None, wandb=None)
    training.setdefault("optim", {})["lr"] = 0.0
    training["scheduler"] = {"type": "constant"}
    training["weight_broadcast"] = {"type": "filesystem"}
    training["tokenizer"] = {"name": tokenizer}
    inference["weight_broadcast"] = {"type": "filesystem"}
    inference.setdefault("model", {})["name"] = checkpoints["A"]["directory"]
    inference.setdefault("vllm_extra", {})["tokenizer"] = tokenizer
    inference["server"] = {"host": "127.0.0.1", "port": request["port"]}
    inference["output_dir"] = str(root / "sampler")
    inference["parallel"] = {"tp": len(request["devices"]["sampler"]), "dp": 1}
    infer = InferenceConfig.model_validate(inference)
    if request.get("diagnostic_blas_preference") is not None:
        capture.require(infer.shared_fa2_diagnostic is not None, "Diagnostic BLAS preference requires shared FA2")
    if infer.shared_fa2_diagnostic is not None:
        capture.require(
            not capture.attention_layers(request), "Shared FA2 diagnostic excludes attention operand observers"
        )
        capture.require(
            training["model"]["attn"] == "flash_attention_2"
            and training["model"].get("compute_dtype", "bfloat16") == "bfloat16",
            "Shared FA2 diagnostic requires the BF16 FA2 trainer",
        )
    capture.require(
        infer.slurm is None and infer.deployment.type == "single_node", "smoke uses the caller's local allocation"
    )
    (root / "inference.toml").write_text(tomli_w.dumps(to_toml_dict(infer)))
    trainers = {}
    for phase, key in (("fixed", "A"), ("reloaded", "B"), ("rollout", "B")):
        config = copy.deepcopy(training)
        config["model"]["name"] = checkpoints[key]["directory"]
        config["output_dir"] = str(root / phase)
        trainer = TrainerConfig.model_validate(config)
        capture.require(
            trainer.model.cp == 1
            and trainer.model.lora is None
            and not trainer.model.debug.random_init
            and trainer.data.fake is None,
            "smoke requires real checkpoint/data, CP1 and no LoRA",
        )
        # Native packer discovers this ordinary single run and consumes its native batch.
        orch = OrchestratorConfig.model_validate(
            {
                "output_dir": str(root / phase / "run_default"),
                "model": {"name": checkpoints[key]["directory"]},
                "max_steps": 1,
                "seq_len": trainer.model.seq_len,
                "batch_size": len(request["cases"]),
                "group_size": 1,
                "weight_broadcast": {"type": "filesystem"},
                "optim": {"lr": 0.0},
                "renderer": {"name": "default"},
            }
        )
        control = root / phase / "run_default" / "control"
        control.mkdir(parents=True)
        (control / "orch.toml").write_text(tomli_w.dumps(to_toml_dict(orch)))
        (root / (phase + ".trainer.toml")).write_text(tomli_w.dumps(to_toml_dict(trainer)))
        trainers[phase] = trainer.model_dump(mode="json")
    return trainers, infer.model_dump(mode="json")


def validate_producer_revisions(provenance):
    for role in ("trainer", "sampler"):
        revision = provenance[role].get("producer_revision")
        capture.require(
            isinstance(revision, str) and re.fullmatch(r"[a-f0-9]{40}", revision),
            f"{role} producer_revision must be an exact 40-character lowercase hexadecimal Git revision",
        )


def runtime_profiles(provenance, trainer, inference, devices, *, diagnostic_blas_preference=None):
    """Project native resolved controls; the site supplies only runtime identity/facts."""
    validate_producer_revisions(provenance)
    result = {}
    model = trainer["model"]
    extra = inference["vllm_extra"]
    if model.get("compute_dtype", "bfloat16") == "float32":
        capture.require(
            inference["model"]["dtype"] == "float32"
            and inference["preserve_hf_qwen3_ops"]
            and not inference["enable_fp32_lm_head"]
            and extra["attention_backend"] == "TRITON_ATTN"
            and extra.get("kv_cache_dtype", "auto") == "auto",
            "FP32 capture requires a preserved-HF FP32 sampler, native head, TRITON_ATTN and auto KV-cache dtype",
        )
    capture.require(
        model["impl"] == "hf" and model["ep"] == 1, "initial smoke qualifies the native HF FSDP path with explicit EP1"
    )
    capture.require(
        model["attn"] != "auto"
        and inference["model"]["dtype"] != "auto"
        and "attention_backend" in extra
        and "enable_chunked_prefill" in extra,
        "qualification needs explicit attention, dtype and chunked-prefill controls",
    )
    capture.require(extra.get("logprobs_mode") == "raw_logprobs", "set sampler logprobs_mode=raw_logprobs explicitly")
    capture.require(
        model["compile"] is None and inference["model"]["enforce_eager"],
        "initial smoke requires eager trainer and sampler execution",
    )
    capture.require(type(inference["enable_prefix_caching"]) is bool, "set sampler prefix caching explicitly")
    for role in ("trainer", "sampler"):
        facts = provenance[role]
        capture.require(
            set(facts) == {"environment_manifest", "producer_revision", "site", "container", "hardware"},
            "site provenance requires environment, producer revision, site, container and hardware",
        )
        capture.require(facts["hardware"] and isinstance(facts["hardware"], dict), "identify runtime hardware")
        effective = {
            "dtype": "torch."
            + (model.get("compute_dtype", "bfloat16") if role == "trainer" else inference["model"]["dtype"]),
            "quantization": model["quantization"] if role == "trainer" else inference["quantization"],
            "kv_cache_dtype": None if role == "trainer" else extra.get("kv_cache_dtype", "auto"),
            "attention_backend": model["attn"] if role == "trainer" else extra["attention_backend"],
            "tp_size": 1 if role == "trainer" else inference["parallel"]["tp"],
            "prefix_caching": False if role == "trainer" else inference["enable_prefix_caching"],
            "chunked_prefill": False if role == "trainer" else extra["enable_chunked_prefill"],
            "cuda_graphs": False,
            "compile": False,
            "logprob_kernel": "native_fused_lm_head" if role == "trainer" else "native_vllm_raw_logprobs",
            "hardware": facts["hardware"],
            "distributed_layout": {"processes": len(devices[role]), "nodes": 1},
        }
        if diagnostic_blas_preference is not None:
            effective["diagnostic_blas_preference"] = diagnostic_blas_preference
            if role == "sampler":
                effective["diagnostic_sampler_linear"] = "torch"
                effective["diagnostic_linear_environment"] = {
                    "before": os.environ.get("VLLM_ROCM_USE_SKINNY_GEMM"),
                    "selected": "0",
                }
        if role == "trainer":
            effective["native_model_config"] = {k: v for k, v in model.items() if k != "name"}
            effective["native_trainer_config"] = {k: v for k, v in trainer.items() if k not in ("model", "output_dir")}
        else:
            effective["native_inference_config"] = inference
            if inference.get("shared_fa2_diagnostic") is not None:
                effective["attention_intervention"] = {
                    "kind": "shared_fa2_diagnostic",
                    **inference["shared_fa2_diagnostic"],
                    "scope": "All-layer BF16 FA2 diagnostic with paged-KV gather; no performance claim",
                }
        result[role] = {k: v for k, v in facts.items() if k != "hardware"}
        result[role].update(
            engine="prime-rl-trainer" if role == "trainer" else "prime-rl-vllm",
            capture_code=capture.file_digest(capture.__file__),
            effective_config=effective,
            engine_ids=[f"trainer-{rank}" for rank in range(len(devices[role]))]
            if role == "trainer"
            else ["sampler-0"],
        )
    return result


def validate_request(request):
    from prime_rl.utils.parity_blas import validate_option

    validate_option(request.get("diagnostic_blas_preference"))
    capture.require(
        (request.get("diagnostic_blas_preference") is None and request.get("diagnostic_sampler_linear") is None)
        or (
            request.get("diagnostic_blas_preference") == "cublas"
            and request.get("diagnostic_sampler_linear") == "torch"
        ),
        "Select both matched BLAS and explicit sampler torch-linear diagnostics",
    )
    validate_producer_revisions(request["runtime"])
    capture.block0_positions(request)
    capture.attention_layers(request)
    capture.require(request["profile"] in ("smoke", "verification"), "profile must be smoke or verification")
    capture.require(
        request["schema_version"] == 1 and type(request["simulation"]) is bool,
        "require schema 1 and explicit simulation lineage",
    )
    capture.require(type(request["port"]) is int and 1024 <= request["port"] <= 65535, "invalid HTTP port")
    capture.require(
        type(request["timeout_seconds"]) in (int, float)
        and math.isfinite(request["timeout_seconds"])
        and request["timeout_seconds"] > 0,
        "set a finite positive execution budget",
    )
    for role in ("trainer", "sampler"):
        validate_devices(request["devices"][role])
    capture.require(
        not set(request["devices"]["trainer"]) & set(request["devices"]["sampler"]),
        "trainer and sampler devices overlap",
    )
    for mode in ("fixed", "rollout"):
        policy = request["tolerances"][mode]
        capture.require(
            policy["review_reference"] and policy["rationale"], "declare reviewed numerical tolerance rationale"
        )
        capture.require(
            all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in policy["limits"].values()),
            "numerical tolerances must be finite and nonnegative",
        )
        capture.require(
            type(policy["min_cases"]) is int and 0 < policy["min_cases"] <= len(request["cases"]),
            "insufficient planned probe cases",
        )
        required = {
            "mean_abs_delta",
            "p99_abs_delta",
            "max_abs_delta",
            "mean_pointwise_k3_fp64" if mode == "fixed" else "mean_sampled_action_k3_fp64",
        }
        capture.require(
            set(policy["limits"]) == required
            and type(policy["min_tokens_per_case"]) is int
            and policy["min_tokens_per_case"] > 0
            and math.isfinite(policy["logprob_floor"])
            and policy["logprob_floor"] < 0,
            "incomplete numerical coverage or sentinel policy",
        )


def prepare(request, output):
    from transformers import AutoTokenizer

    output = Path(output).resolve()
    validate_request(request)
    capture.require(not output.exists(), "use a fresh smoke output directory")
    output.mkdir(parents=True, mode=0o700)
    write_json(output / "request.json", request)
    tokenizer_snapshot = snapshot(request["tokenizer"], output / "tokenizer", tokenizer=True)
    request = {**request, "tokenizer": tokenizer_snapshot["directory"]}
    checkpoints = {key: {"directory": str(output / key)} for key in ("A", "B")}
    trainers, inference = native_configs(request, output, checkpoints)
    tokenizer_root = Path(request["tokenizer"]).resolve()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_root, local_files_only=True, trust_remote_code=False)
    tokenizer_files = tokenizer_snapshot["files"]
    template = (
        (tokenizer_root / "chat_template.jinja").read_text()
        if (tokenizer_root / "chat_template.jinja").exists()
        else json.loads((tokenizer_root / "tokenizer_config.json").read_text())["chat_template"]
    )
    train = trainers["fixed"]
    fixed, rollout = build_probes(
        tokenizer,
        request["cases"],
        train["model"]["seq_len"],
        len(request["devices"]["trainer"]),
        request["completion_tokens"],
    )
    runtime = runtime_profiles(
        request["runtime"],
        train,
        inference,
        request["devices"],
        diagnostic_blas_preference=request.get("diagnostic_blas_preference"),
    )
    checkpoints = {key: snapshot(request["checkpoints"][key], output / key) for key in ("A", "B")}
    capture.require(
        capture.digest(checkpoints["A"]["files"]) != capture.digest(checkpoints["B"]["files"]),
        "before/after checkpoints must differ",
    )
    plan = {
        "schema_version": 1,
        "kind": "prime_rl_parity_plan",
        "simulation": request["simulation"],
        "profile": request["profile"],
        "trainer_ranks": list(range(len(request["devices"]["trainer"]))),
        "sampler_worker_ranks": list(range(len(request["devices"]["sampler"]))),
        "checkpoints": checkpoints,
        "runtime": runtime,
        "tokenizer_asset": {"directory": str(tokenizer_root), "files": tokenizer_files},
        "tokenizer": capture.digest(tokenizer_files),
        "chat_template": capture.digest(template),
        "phases": {},
    }
    if request.get("diagnostic_blas_preference") is not None:
        plan["diagnostic_blas_preference"] = request["diagnostic_blas_preference"]
        plan["diagnostic_sampler_linear"] = request["diagnostic_sampler_linear"]
    if capture.hidden_vectors_enabled(request):
        plan["capture_hidden_vectors"] = True
    if capture.attention_layers(request):
        plan["capture_attention_layers"] = capture.attention_layers(request)
    if capture.block0_positions(request):
        plan["capture_block0_positions"] = capture.block0_positions(request)
    for phase in ("fixed", "reloaded", "rollout"):
        plan["phases"][phase] = {
            "checkpoint": "A" if phase == "fixed" else "B",
            "policy_version": 0 if phase == "fixed" else 1,
            "mode": "rollout" if phase == "rollout" else "fixed_score",
            "probes": rollout if phase == "rollout" else fixed,
            "tolerance": request["tolerances"]["rollout" if phase == "rollout" else "fixed"],
        }
    write_json(output / "plan.json", plan)
    write_json(output / "effective-configs.json", {"trainers": trainers, "inference": inference})
    capture.verify_tokenizer(plan, tokenizer_root)
    return plan


def request_json(base, path, payload=None, headers=None, timeout=30):
    request = urllib.request.Request(
        base + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read()
        return json.loads(body) if body else None


def send_batch(plan, phase, journal, output):
    from prime_rl.transport import TrainingBatch, TrainingSample
    from prime_rl.transport.filesystem import FileSystemTrainingBatchSender

    records = [
        row["payload"]
        for row in (json.loads(line) for line in Path(journal).read_text().splitlines())
        if row["event"] == "sampler_record"
    ]
    probes = {probe["case_id"]: probe for probe in plan["phases"][phase]["probes"]}
    capture.require(
        len(records) == len(probes) and {r["case_id"] for r in records} == set(probes),
        "missing/duplicate sampler probes",
    )
    examples = []
    for row in records:
        probe = probes[row["case_id"]]
        tokens = row["token_ids"]
        mask = (
            probe["loss_mask"]
            if phase != "rollout"
            else [False] * len(probe["prompt_token_ids"]) + [True] * (len(tokens) - len(probe["prompt_token_ids"]))
        )
        capture.require(
            len(tokens) == len(row["logprobs"]) == len(mask)
            and all(score is not None for score, selected in zip(row["logprobs"], mask) if selected),
            "missing selected-token sampling probabilities",
        )
        examples.append(
            TrainingSample(
                token_ids=tokens,
                mask=mask,
                logprobs=[0.0 if x is None else x for x in row["logprobs"]],
                temperatures=[1.0] * len(tokens),
                env_name=row["case_id"],
                advantages=[1.0] * len(tokens),
            )
        )
    asyncio.run(
        FileSystemTrainingBatchSender(Path(output) / phase / "run_default").send(
            TrainingBatch(examples=examples, step=1)
        )
    )


def peek_exit(process):
    """Observe status without releasing the owned PID for possible reuse."""
    state = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    if state is None:
        return None
    return state.si_status if state.si_code == os.CLD_EXITED else -state.si_status


def wait_owned(process, timeout):
    deadline = time.monotonic() + timeout
    while True:
        status = peek_exit(process)
        if status is not None:
            return status
        if time.monotonic() >= deadline:
            raise subprocess.TimeoutExpired(process.args, timeout)
        time.sleep(0.05)


def stop(process):
    if getattr(process, "_parity_group_closed", False):
        return
    # Group cleanup also reaches workers whose launcher already exited.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait(timeout=20)
        process._parity_group_closed = True
        return
    try:
        wait_owned(process, timeout=20)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=20)
    process._parity_group_closed = True


def require_rocm():
    import torch

    capture.require(
        torch.version.hip is not None and torch.cuda.is_available(), "this site runner requires real ROCm devices"
    )


def deadline_expired(signum, frame):
    raise TimeoutError("native smoke execution budget expired")


@contextmanager
def blocked_shutdown_signals():
    """Defer shutdown until ownership or cleanup is recorded, including with threads.

    Use on the main thread; do not replace handlers inside the protected section.
    A thread mask alone cannot defer Python handlers for process-directed signals
    delivered to another, unmasked thread.
    """
    pending = []
    handlers = {}

    def defer(signum, frame):
        pending.append((signum, frame))

    try:
        with ExitStack() as restore:
            for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
                handlers[signum] = signal.getsignal(signum)
                if handlers[signum] != signal.SIG_IGN:
                    restore.callback(signal.signal, signum, handlers[signum])
                    signal.signal(signum, defer)
            previous = signal.pthread_sigmask(signal.SIG_BLOCK, set(handlers))
            # Unmask while deferring handlers still own any pending delivery.
            restore.callback(signal.pthread_sigmask, signal.SIG_SETMASK, previous)
            yield
    finally:
        for signum, frame in pending:
            handler = handlers[signum]
            if callable(handler):
                handler(signum, frame)
            elif handler == signal.SIG_DFL:
                os.kill(os.getpid(), signum)


def start_owned(name, argv, role, environment, root, processes, receipts):
    """Register a new process group before shutdown handlers can run.

    Keep its leader unreaped with ``wait_owned`` until ``stop`` cleans the group.
    """
    log = (Path(root) / (name + ".log")).open("xb")
    command = [
        sys.executable,
        "-c",
        "import os,signal,sys; signal.pthread_sigmask(signal.SIG_SETMASK, []); os.execv(sys.argv[1],sys.argv[1:])",
        *argv,
    ]
    with blocked_shutdown_signals():
        try:
            process = subprocess.Popen(
                command,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            processes.append(process)
            receipts.append({"name": name, "argv": argv, "pid": process.pid, "role": role, "returncode": None})
        finally:
            log.close()
    return process


def run(request, root, plan):
    require_rocm()
    capture.require(
        signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0), "run in a dedicated process without an existing alarm"
    )
    root = Path(root).resolve()
    started = time.monotonic()
    deadline = started + request["timeout_seconds"]
    environment = {
        "PRIME_RL_PARITY_PLAN": str(root / "plan.json"),
        "PRIME_RL_PARITY_OUTPUT": str(root / "journals"),
        "PRIME_RL_PARITY_PHASE": "fixed",
    }
    processes, receipts, cleanup_errors = [], [], []

    def launch(name, argv, role, extra):
        from prime_rl.utils.parity_blas import diagnostic_environment

        return start_owned(
            name,
            argv,
            role,
            diagnostic_environment(
                plan, role, {**devices_environment(request["devices"][role]), **environment, **extra}
            ),
            root,
            processes,
            receipts,
        )

    result = {
        "status": "failed",
        "scope": "native_parity_capture",
        "simulation": plan["simulation"],
        "processes": receipts,
        "cleanup_allowance_seconds_per_live_group": 40,
    }
    previous_alarm = signal.signal(signal.SIGALRM, deadline_expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, request["timeout_seconds"])
        sampler = launch(
            "sampler",
            [sys.executable, "-m", "prime_rl.entrypoints.inference", "@", str(root / "inference.toml")],
            "sampler",
            {},
        )
        base = f"http://127.0.0.1:{request['port']}"
        while True:
            capture.require(
                time.monotonic() < deadline and peek_exit(sampler) is None, "sampler failed or startup deadline expired"
            )
            try:
                status = request_json(base, "/parity/status", timeout=2)
                capture.require(
                    status == {"enabled": True, "plan": capture.digest(plan)},
                    "port belongs to another service or another parity plan; refusing weight updates",
                )
                break
            except urllib.error.HTTPError:
                raise
            except (urllib.error.URLError, ConnectionError):
                time.sleep(1)
        for phase, spec in plan["phases"].items():
            remaining = deadline - time.monotonic()
            capture.require(remaining > 0 and peek_exit(sampler) is None, "sampler failed or smoke deadline expired")
            capture.require(
                request_json(base, "/parity/status", timeout=min(remaining, 10))
                == {"enabled": True, "plan": capture.digest(plan)},
                "sampler plan identity changed",
            )
            response = request_json(
                base,
                "/parity/update_weights",
                {
                    "weight_dir": plan["checkpoints"][spec["checkpoint"]]["directory"],
                    "parity_phase": phase,
                    "plan": capture.digest(plan),
                },
                timeout=remaining,
            )
            capture.require(response == {"status": "ok"}, "native weight update was not acknowledged")
            for probe in spec["probes"]:
                remaining = deadline - time.monotonic()
                capture.require(remaining > 0, "smoke deadline expired")
                params = {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": -1,
                    "logprobs": 1,
                    "prompt_logprobs": 1 if phase != "rollout" else None,
                    "seed": request["seed"],
                    "max_tokens": request["completion_tokens"] if phase == "rollout" else 1,
                }
                request_json(
                    base,
                    "/inference/v1/generate",
                    {
                        "model": plan["checkpoints"]["A"]["directory"],
                        "token_ids": probe["prompt_token_ids"],
                        "sampling_params": params,
                        "stream": False,
                    },
                    headers={"x-prime-parity-case": probe["case_id"]},
                    timeout=remaining,
                )
            send_batch(plan, phase, root / "journals" / f"{phase}.sampler.sampler-0.jsonl", root)
            trainer = launch(
                phase,
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc_per_node",
                    str(len(request["devices"]["trainer"])),
                    "--module",
                    "prime_rl.entrypoints.trainer",
                    "@",
                    str(root / (phase + ".trainer.toml")),
                ],
                "trainer",
                {"PRIME_RL_PARITY_PHASE": phase},
            )
            status = wait_owned(trainer, timeout=max(0.01, deadline - time.monotonic()))
            capture.require(status == 0, f"native trainer failed during {phase}; inspect retained log")
            stop(trainer)
        result["status"] = "captured"
    except BaseException as error:
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        try:
            with blocked_shutdown_signals():
                signal.setitimer(signal.ITIMER_REAL, 0)
                for process, receipt in zip(processes, receipts):
                    try:
                        stop(process)
                    except (OSError, subprocess.TimeoutExpired) as error:
                        receipt["cleanup_error"] = str(error)
                        cleanup_errors.append(receipt["name"])
                    receipt["returncode"] = process.returncode
                    receipt["log_sha256"] = capture.file_digest(root / (receipt["name"] + ".log"))
                if cleanup_errors:
                    result["status"] = "cleanup_failed"
                result["elapsed_seconds"] = time.monotonic() - started
                write_json(root / "processes.json", result)
        finally:
            signal.signal(signal.SIGALRM, previous_alarm)
    capture.require(not cleanup_errors, "owned process cleanup failed; inspect processes.json")
    return result


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        request = json.loads(args.request.read_text())
        plan = prepare(request, args.output)
        if not args.prepare_only:
            run(request, args.output, plan)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
