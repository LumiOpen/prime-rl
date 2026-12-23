---
name: start-run
description: How to launch prime-rl training runs — the `rl`, `sft`, and `inference` entrypoints, their config classes, and single-node/SLURM/dry-run modes. Use when starting a run or picking the right entrypoint.
---

# Start a run

All entrypoints run via `uv run <command>` and accept TOML configs via `@ path/to.toml` plus CLI overrides.

For the opt-in fixed-forward attention diagnostic, use the separate
[`matched_attention_driver` guide](../../../docs/advanced.md#matched-attention-diagnostic-core).
It consumes a fresh ordinary parity capture with execution context and decoder
boundaries. Keep its output in a new attempt, clear inherited `PRIME_RL_PARITY_*`
activation, and retain failed captures. Stable controls do not qualify RL training.
Diagnostic RPC results must contain plain metadata accepted by strict MessagePack
serialization. Keep worker state intact and reject unsupported return values at
the RPC boundary; do not enable pickle fallback for diagnostic metadata.
If metadata conversion rejects a response, retain the failed attempt and use a
fresh engine: the worker method may already have changed state before returning.

## Config system at a glance

[`pydantic-config`](https://github.com/PrimeIntellect-ai/pydantic-config) — Pydantic-based TOML + CLI loader. Highlights (see the `configs` skill for full mechanics):

- Config files via `@ path` (TOML / YAML / JSON); CLI args layer on top, deep-merged with class defaults.
- Nested groups via dotted CLI paths — kebab-case on the CLI, snake_case in TOML.
- Bool toggles: bare `--flag` enables, `--no-flag` disables (nested too).
- Lists: space-separated or JSON literal. Dicts: JSON literal, deep-merged with file values.
- Optional sub-configs (`WandbConfig | None`): bare `--wandb` enables defaults; `--wandb @ wandb.toml` enables from a file; `--no-wandb` disables.
- Discriminated unions are switched by the `type` tag (e.g. `--optimizer.type muon`).
- Validation aliases let renamed fields keep working; legacy keys can be remapped in a `model_validator(mode="before")`.
- Auto-generated `--help` panels from `Field(description=...)` or PEP 224 docstrings.
- Friendly errors: required-field boxes, validator errors point at the offending flag, unknown flags get a "did you mean" hint.

## `rl` — RL training

Launches inference server, orchestrator, and trainer as subprocesses.

```bash
uv run rl @ examples/basic/reverse-text/rl.toml
uv run rl @ examples/basic/reverse-text/rl.toml --dry-run                                # write scripts, don't run
```

- Config: `RLConfig` (`packages/prime-rl-configs/src/prime_rl/configs/rl.py`)
- Entrypoint: `src/prime_rl/entrypoints/rl.py`
- SLURM: single- and multi-node
- Environment packages: before launching a config with a non-core verifier env id,
  verify the package imports under `uv run` (for example
  `uv run python -c "import importlib.util; print(importlib.util.find_spec('r2e_gym_v1'))"`).
  If a local env exists under `deps/research-environments/environments/` or
  `deps/verifiers/environments/` but does not import, install the env workspace
  members with `uv sync --all-packages` (all) or `uv sync --package prime-rl
  --package <env>` (one) — they're auto-discovered, no `pyproject.toml` edit needed.
- For local Dolci IFEval inputs, distinguish a `save_to_disk` directory
  (`state.json` plus Arrow files) from a dataset repository containing Parquet
  shards. The loader accepts both. Check `env.get_dataset(n=1)` before launching
  workers; importing the package alone does not exercise input loading.
- The four Dolci EN/FI single- and multi-turn loaders also check their NLTK
  sentence/word tokenizers during construction. Provision pinned Punkt assets in
  the runtime image or through `NLTK_DATA`; missing or corrupt assets fail before
  sampling, and loaders never download them automatically.

### Run a prepared configuration

Before an expensive mixed-environment RL run, use the native
[fixed-cohort yield check](../../../docs/cohort-yield.md) with tasks and admission
targets chosen before outputs. It reuses the dispatcher, GRPO, filters and mixer
without training. A selected-arm screen measures eligible payloads; only the
all-arm quota phase proves complete post-filter batches. Use fresh stationary
filesystem/request_drain servers and keep failed/no-batch attempts. Never relax
filters or replace tasks after seeing their rewards to obtain admission.
For a pinned single-node component preparation, use the provisioned interpreter:

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" \
  python -m prime_rl.utils.run_cohort PREPARED \
  --cohort groups.json --output NEW --timeout-seconds N
```

It owns the prepared policy/judge slots, uses separate stationary filesystem
inputs and leaves the training preparation unchanged. No manual services manifest
or observation variables are needed. The output must be fresh and outside the
preparation; the allocation must expose its explicit full device assignment.
Use `configs/prelude/run3-services/bounded-32k` for the nine-arm, 32K policy/48K
judge qualification candidate, with actual runtime/provider bindings. Its eight
updates and batch16/group4 are bounded engineering settings, not a historical
Run3d optimizer replay or numerical qualification.
The cohort's declared deadline also reaches the serving HTTP client, including
legacy environment bridges; a shorter explicit `model.client.request_timeout_s`
still applies and can poison the engine when a submitted request expires.
Keep startup and terminal cleanup outside the orchestrator's rollout budget.
After a deadline, remote environment requests can remain active: bounded closure
may fail before environment shutdown. Preserve that failure and use fresh engines.
Keep policy servers alive until the screen records terminal closure for every
replica. Captured scoring requires these durable native journal closures;
terminating the servers alone does not supply them.

Use native preparation to bind a recipe, local model and site settings once. Add
`--pin-parent` when the preparation will be executed; it records the complete local
parent inventory and requires trainer, orchestrator and inference to use that parent.
Configuration-only preparation remains available without the flag.

For separated components, `--pin-parent` preparation and the pre-launch asset
check call the orchestrator's native exclusion loader. `exclude_tasks_path` must
contain one JSON object mapping environment names to task-index lists, such as
`{"english-math": [0, 2]}`. Use `{}` for an intentional empty exclusion set;
an empty file or a top-level JSON list is invalid. Validate the bound file in the
same runtime namespace before reserving GPU roles. Configuration-only preparation
does not read this local input, and format validation is not an input identity pin.

```bash
uv run python -m prime_rl.utils.prepare_rl --config recipe.toml --bindings bindings.json --site site.toml --output prepared --pin-parent
uv run python -m prime_rl.utils.run_prepared prepared --timeout-seconds 3600
```

Run the second command inside the intended allocation. This boundary supports a
fresh, single-node managed filesystem `request_drain` run with one full-model trainer,
a finite configured horizon, a full trainer checkpoint and a safetensors HF export.
Set `trainer.enable_token_export=true` in the recipe so the final observation can
join sampled tokens to every training step. Plan one prepared run per allocated node;
this wrapper does not coordinate competing GPU or port reservations.
It launches ordinary `rl @ prepared/rl.toml`; scientific settings stay in that config.
Prepare a new directory for each attempt. Keep failed directories intact.

For a separated-component schema-2 handoff from `prepare_components`, run the same
`run_prepared` command once per node in one existing homogeneous Slurm step.
With T trainer nodes and G GPUs per node, require T+1 tasks/nodes, one task per
node, `SLURM_PROCID == SLURM_NODEID`, and `SLURM_LOCALID=0`. Tasks 0..T-1 each
launch static torchrun with G local ranks; task T owns TP1/DP1 policy inference,
the CPU orchestrator and completion collection. Native code does not submit or
nest scheduler steps. Reserve G devices on every node; policy selects its first
assigned device and leaves G-1 reserved devices unused.

Set `PRIME_RL_TRAINER_RDZV_PORT` explicitly to an available site-owned port in
1024..65535 on trainer task zero. Every worker must see the same preparation,
parent, pinned source files and port, with an explicit numeric GPU assignment;
missing device selectors do not fall back to all-device discovery. Bind the
orchestrator's sole policy endpoint to loopback during preparation. Keep worker
runtime homes/caches/tmp isolated outside this command. The source-selected
Python and native config producer must match preparation on every worker.

The policy worker exclusively claims `component-execution`, publishes bootstrap
and task placement, waits for policy readiness and releases the trainers with
the orchestrator. Every worker supervises only its local process trees. Successful
trainer and orchestrator exits plus durable request-drain closure/acknowledgement
authorize intentional policy shutdown. Each task writes its own preflight and
lifecycle receipts; only their complete, matching set can produce schema-2
completion. Failed or stale attempts are retained and cannot be resumed. A
generated plan and CPU process simulation do not qualify real distributed training.
While schema-2 workers are active, `run-completion.json` has `status="incomplete"`
and no failure. A caught worker/coordinator error publishes explicit failure;
only all successful terminal joins produce `status="completed"`.
After a shared launch exists, failure handling cleans every local component and
publishes its lifecycle before waiting for the coordinator's final failed report.
The CLI delays its nonzero exit until that release or a bounded failure timeout,
so scheduler kill-on-bad-exit cannot normally preempt a slower peer's cleanup.
Missing or unclean receipts remain unqualified. Repeated signals do not abort
this wait; SIGKILL, node loss, blocked storage and scheduler expiry are unsupported.
See the [configs skill](../../configs/SKILL.md) for native deployment constraints.

Schema-2 native BF16 uses the ordinary standalone inference entrypoint, which
disables skinny GEMM before vLLM server import and records its inherited value.
Remove inherited/authored `PRIME_RL_NATIVE_BF16_*` markers; the process owns them.
Retain the exact accepted BLAS/provider/runtime controls for both roles. The
completion report must contain `configured.native_bf16` and the joined native
trainer, sampler and request receipts. At least two updates and a real request
after a physical reload are required. Source integration and CPU shims do not
qualify the actual placement or distributed arithmetic.

For schema-2 native NCCL, use the prepared pool's owned
`/consistent/init_broadcaster` operation exactly once before sampling. Direct
`/init_broadcaster` and `/update_weights` remain blocked. Retain every transfer
descriptor, ready/go record and sender completion under its unique NCCL transfer
directory; these metadata files are not filesystem weight checkpoints. The
pool waits for the trainer's `STABLE` publication before resolving a startup
descriptor, bounded by the authored transport timeout. Budget drain, transfer,
receipt reconciliation and whole-group teardown separately from the HTTP POST.
The receiver and sender hash the actual full wire buffers, including host copies,
and synchronize before accepting completion. Any failure poisons the entire
transfer group and signals all prepared supervisors to stop every participant.
Do not retry a collective or reuse the communicator. Preserve the failed attempt.
Startup v0 uses physical generation one; completion needs real requests from
that startup transfer and a later joined optimizer-update transfer. Final unused
broadcasts remain skipped. Completed reports add `transfer_receipts`; existing
filesystem receipts cannot qualify NCCL. The small policy-only example has one
trainer rank, two isolated policy engines, five updates and no judge. Its horizon
leaves the normal lag gate closed after batch two until v1 arrives. A two-update
NCCL run skips every trained broadcast and cannot satisfy the completion check.

For the separate [fixed-roster checkpoint recovery](../../../docs/checkpoint-recovery.md)
route, source preparation must already contain pinned recovery inputs. Stop every
owned task and retain all lifecycle/cleanup receipts before sealing one explicit
interval. Hard node loss without those receipts is unsupported. Prepare a fresh
attempt with the sealed manifest; never set authored `ckpt.resume_step`, reuse an
output, retry an old collective or silently select the latest checkpoint. Startup
policy N has zero updates in the new attempt; completion covers N+1 through the
unchanged original horizon and still requires a real trained-transfer request.
Every trainer rank must have checkpoint and restore receipts plus its own RNG;
the frozen judge parent and config remain pinned. Restart the complete policy
and judge roster in fresh processes. Use the recovery services example's original
eight-update horizon and interval three, not an already-running five-update
attempt without recoverable checkpoints. CPU Gloo/DTensor proof does not qualify
GPU FSDP, NCCL, model fit or numerical behavior.

For an optional final artifact check after the recovered attempt has stopped, use
the native [CPU auditor](../../../scripts/parity_diagnostics/checkpoint_audit/README.md)
on immutable checkpoint/export artifacts.
Use the original `trainer.effective.toml`, the explicit `recovery.json` and the
exact training PyTorch runtime. Warmup may extend beyond the absolute horizon.
The auditor validates saved state and declared recovery metadata; native restore,
completion and cleanup receipts separately establish execution.

`run-completion.json` records the submitted and effective configs, parent and native
source inventories, each rank's observed optimizer steps, final saved artifacts,
closed training observations and the original process-supervision report. Completion
is unqualified: checkpoint tensor auditing, evaluation, dependency/container proof and
Slurm terminal evidence remain separate checks. FP32 runs also prepare and pin the
native final-readback config before training; unsupported readback settings fail early.
The runner owns its observation identity and process controls, so remove inherited
`PRIME_RL_OBSERVATION_*`, `PRIME_RL_SUPERVISOR_ID`, `PRIME_RL_PARITY_*` and
`PRIME_RL_EXACT_*` or `PRIME_RL_PORT_BASE` values rather than overriding them in
component environments. Configure the selected Python runtime outside the recipe;
authored `PATH`, `PYTHONPATH` and `PYTHONHOME` overrides are rejected. Native component
children use that same Python interpreter and retain observed trainer source identity.
Remove inherited or authored `PYTHON_EXEC` overrides as well; the selected executable
path and environment prefix are retained without collapsing distinct virtual environments.

`--timeout-seconds` limits the native process lifetime. Cleanup and the existing
30-second final observation drain follow, then streamed artifact inventories are
collected. The enclosing execution stage must allow and enforce time for that work;
this flag is not a deadline for the complete preparation and collection operation.
Separated workers use local monotonic deadlines, a 27-second code budget per
local component (TERM, KILL and wait), and a 30-second final observation drain.
Failure finalization adds coordinator wait B=max(180, largest local cleanup
budget+60) and peer wait B+coordinator cleanup budget+60 after local cleanup.
For the three-host services recipe these waits are 180 and 321 seconds. The outer
step timeout must cover those phases and artifact hashing. See the
[recovery guide](../../../docs/checkpoint-recovery.md#seal-a-stopped-interval-and-prepare-a-new-attempt)
for planned signal ownership and headroom. Use kill-on-bad-exit
and step cancellation as additional scheduler backstops. The checkpoint auditors'
`--config` accepts either the combined effective config or schema-2
`trainer.effective.toml`; tensor and optimizer requirements are identical.

## `sft` — SFT training

Launches torchrun internally — never call torchrun directly.

```bash
uv run sft @ examples/basic/reverse-text/sft.toml
uv run sft @ examples/basic/reverse-text/sft.toml --slurm
uv run sft @ examples/basic/reverse-text/sft.toml --dry-run
```

- Config: `SFTConfig` (`packages/prime-rl-configs/src/prime_rl/configs/sft.py`)
- Entrypoint: `src/prime_rl/entrypoints/sft.py`
- SLURM: single- and multi-node

## `inference` — vLLM server

For a filesystem diagnostic that requires one physical weight generation per
request, set `inference.weight_update_consistency = "request_drain"` in the RL
config. The combined config derives the client protocol and rejects conflicting
settings. Read the [request-consistent reload contract](../../../docs/advanced.md#request-consistent-filesystem-reloads)
before using it: support is deliberately restricted, cancellation without terminal
output requires a fresh full engine, and passing this protocol does not establish
numerical parity. Do not repair a failed attempt by relaxing its generation guard
or changing dtypes. Preserve failed evidence and start a new engine/run identity.
The runtime requires a writable `PRIME_RL_OBSERVATION_DIR`, fresh UUID
`PRIME_RL_OBSERVATION_ID`, and `PRIME_RL_OBSERVATION_REQUIRED=1`; config authoring
does not. Finish admitted requests before the strict final observer audit. Its
closed-evidence checks must not replace the separate live crossing guard.
For a new serving runtime, check native app construction and route restrictions
before model work. In `request_drain`, use `/consistent/status` and the native
token endpoint for smoke checks; the chat-completion check below applies to the
asynchronous mode. A startup failure is not permission to remove the route guard.

At the final authored batch, `request_drain` stops scheduling, finishes admitted
rollouts, joins the current weight update and permanently closes policy admission.
The existing `inference.request_drain_timeout_s` also bounds this terminal phase.
A timeout, poisoned request or incomplete tail fails the attempt; keep its full
journals and checkpoints. Full RL verification requires the native closure and
orchestrator acknowledgement. It does not prove optimizer completion or qualify
the final exported model. Do not issue a final reload or trim journals to make
shutdown pass. Asynchronous runs keep their existing shutdown behavior.
Strict runs require a positive authored `max_steps`. The standalone orchestrator
defaults its drain budget to 300 seconds during setup; combined RL config derives
it from inference. A standalone client and server each enforce their own budget,
so configure them consistently. After acknowledged closure, ordinary component
cleanup has its own bounded timeout and still fails the process if it expires.
Verify retained attempts using their pinned source version. The sampler-only
`verify_consistency_chain` checks a non-terminal prefix; it cannot certify shutdown.
Never append closure records to historical evidence. Off-policy cancellation during
the terminal tail fails the attempt and must remain visible in its results.

A retained `request_consistency_poisoned` record fails interval and terminal
verification even before requests or loads start. `poison_record_error` on
`GET /consistent/status` means failure recording was incomplete. Use status for
diagnosis only, never closure proof, and never treat a missing poison record as
proof of health.

For a TP1 FP32 diagnostic, use the [complete sampler readback](../../../scripts/parity_diagnostics/READBACK.md)
to compare every weight after each fenced load. Initial BF16 parent upcasts and
post-update FP32 proofs have different scopes. Broadcasts omit HF metadata;
final HF exports must retain it. Check the audited final export by explicitly
reloading it into a fresh diagnostic engine after training has stopped, never by
reopening the training sampler's closed lifetime.

OpenAI-compatible API plus prime-rl custom endpoints (`/update_weights`, `/load_lora_adapter`, `/init_broadcaster`). Always use this entrypoint — never `vllm serve` directly.

```bash
uv run inference --model.name Qwen/Qwen3-0.6B
uv run inference --model.name Qwen/Qwen3-0.6B --model.enforce-eager
```

Smoke checks:

```bash
curl http://<host>:<port>/health
curl http://<host>:<port>/v1/models
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 50}'
```

- Config: `InferenceConfig` (`packages/prime-rl-configs/src/prime_rl/configs/inference.py`)
- Entrypoint: `src/prime_rl/entrypoints/inference.py`
- SLURM: single-node, multi-node, and disaggregated deployments

## Summary

| Command | Purpose | Typical use |
|---------|---------|-------------|
| `rl` | Full RL pipeline | Production RL training |
| `sft` | Supervised fine-tuning | SFT and hard-distill |
| `inference` | vLLM server | Standalone serving / debugging |

## Key paths

- `src/prime_rl/entrypoints/` — `rl`, `sft`, `inference` (+ `trainer`, `orchestrator` for direct launches)
- `packages/prime-rl-configs/src/prime_rl/configs/` — all config classes
- `configs/debug/` — minimal debug configs
- `examples/` — full example configs (e.g. `reverse-text/`)

### Managed schema-2 judge and policy replicas

For the explicit extended component route, `prepare_components --judge judge.toml`
adds an owned frozen rubric judge. A `single_node` deployment runs all components
under one supervisor with the prepared disjoint GPU slots; a `multi_node`
deployment uses a dedicated judge task after the policy tasks. Every
`rubric-judge-env` consumer must bind that model and root HTTP URL exactly.
`--pin-parent` pins both policy and judge model inventories. The judge uses one
API server with authored local TP/DP; set `api_server_count=1` explicitly when
DP exceeds one. It receives no policy observation or reload controls.

`deployment.num_infer_replicas` selects independent TP1/DP1 policy processes;
`policy_replicas_per_node` packs them onto consecutive assigned GPUs, with
consecutive ports from `inference.server.port`. `num_infer_nodes` remains one
per replica; each process is local. The total owned step has T + ceil(R/P) + J
nodes, where T is trainer nodes, R is policy replicas, P is replicas per host
and J is one when a judge is selected. The first policy task is coordinator.
Every endpoint is explicit and must match its observed assigned host. A remote
policy needs a wildcard listen address. Reuse the normal native worker command
once per node; no nested scheduler work is created.

For single-node component recovery, select
`configs/recovery/prelude-services/deployment-single-node.toml` with the existing
TP2 judge profile. Use loopback policy/judge URLs and the assigned node's explicit
NCCL address. Start one worker, retain its complete lifecycle, and use the same
explicit checkpoint seal/restore path. Stop its verified supervisor after every
selected checkpoint receipt is durable. Capture and restore must retain the same
source, runtime, ranks, slot map and service roster; do not convert a separated
source checkpoint into a colocated recovery attempt.

Per-engine request-drain reload and terminal proofs remain mandatory. A failure
in any service stops the attempt; services shut down intentionally only after
trainer/orchestrator closure is verified. See
[`configs/prelude/run3-services`](../../../configs/prelude/run3-services/README.md)
for the bounded tests and separately named proposed full mix. Explicit native
NCCL and sealed fixed-roster recovery use the preparation/recovery contracts
above. Multi-turn and truncation token-flow checks require matching per-turn sampler
spans and explicit native trainer preparation receipts. Adding services does not
qualify renderer behavior, numerical correctness or the historical recipe at a site.
