# Managed Run 3 services

These native schema-2 examples exercise a frozen rubric judge and independent
TP1/DP1 policy replicas. They require explicitly provisioned local assets, a
pinned runtime and an existing homogeneous Slurm step. They do not allocate
nodes, download data or qualify a new model/runtime/layout.

| Example | Purpose | Layout and science |
| --- | --- | --- |
| `bounded-test/` | Service/runtime test, not a learning result | 3 hosts with 2 assigned GPUs each: 2 trainer ranks, 2 policies on one host, one TP1/DP1 judge. Two updates, context 2048, batch 16/group 4; English math and thinking judge arms only. |
| `nccl-policy-test/` | NCCL transport qualification input | 3 hosts with one assigned GPU each: one trainer rank and two TP1/DP1 policies. Five updates, context 2048, batch 16/group 4, reverse-text environment; no judge. |
| `nccl-services-test/` | NCCL services/runtime qualification input | 3 hosts with 4 assigned GPUs each: 4 trainer ranks, 2 policies on one host, one TP1/DP1 judge. Five updates, context 2048, batch 16/group 4; English math and thinking judge arms. |
| [`bounded-32k/`](bounded-32k/README.md) | Full-mix qualification input | One host with 8 GPUs: 4 trainer ranks, 2 policies, one TP2/DP1 judge with 49152 context. Eight updates, policy context 32768, batch 16/group 4 and all nine arms. |
| `full-fresh-filesystem/` | Proposed full reward-mix experiment, not a historical replay | 6 hosts with 8 assigned GPUs each: 8 trainer ranks, 32 policies on 4 hosts, one TP1/DP8 judge. Run 3d's 150 updates, context 32768, batch 1024/group 8 and nine reward arms. |

The full example explicitly replaces historical NCCL with filesystem
`request_drain` and `resume_step=-1` with a fresh output. Selecting the exact
Run 2 global-300 HF weights preserves that weight ancestry but does not restore
optimizer state; selecting SFT v3 starts a different lineage. The parent is never
selected automatically. Numerical controls come from ordinary native BF16.
The separate judge settings are an authored proposal derived from the retained
launcher, not recovered exact Run 3d judge configuration. `PROVENANCE.json`
records these changes. **Confirm this experiment choice before site execution.**

Schema-2 NCCL requires matching explicit native BF16 profiles, one visible GPU
per policy engine, and the authored trainer/orchestrator rendezvous and exact
policy count. `nccl-policy-test` is a new transport experiment, not Run 3d's
reward recipe or recovered optimizer state. Resume remains unsupported here.
Passing CPU preparation does not establish GPU transfer support, 32K fit or
numerical parity. The two NCCL examples are separate qualification inputs:
the policy-only example uses a model that fits one trainer device, while the
Prelude9B services candidate intentionally combines four-way trainer sharding
and the judge. Success on the smaller model does not qualify Prelude9B services.

`nccl-services-test` provides the four-rank ordinary AdamW trainer layout for
the bounded Prelude9B services candidate. It retains BF16 compute, FP32 optimizer
and reduction defaults, activation checkpointing and no CPU optimizer offload.
The one-rank transport example is for models that fit that smaller trainer; it
is not a Prelude9B full-training memory recommendation. Four ranks provide the
intended sharding layout, while actual model memory fit, transfer and arithmetic
still require the selected GPU/runtime qualification. `PROVENANCE.json` beside
the new recipe records its exact changes from `bounded-test`.

The multi-node examples use distinct physical trainer, policy and
judge hosts, with one Slurm task per host and the same assigned device count.
For `nccl-services-test`, the trainer uses four devices, the policy host uses two
isolated one-device engines, and the judge uses one device. Its three hosts
therefore reserve twelve devices and use seven for GPU roles. A larger allocation
can provide a step selecting exactly three of its allocated hosts and assigning
four devices on each. The `single_node` component deployment instead assigns
disjoint role slots on one host, as shown in `bounded-32k`. Both layouts require
their own runtime, memory-fit and numerical qualification.

The five-update NCCL horizon leaves the ordinary dispatch gate closed after
batch two until policy v1 arrives; the final-batch exception does not apply yet.
This makes post-v1 sampling reachable while retaining the existing broadcast
skip and lag rules. In-flight requests and batch composition still determine
actual evidence: completion requires real startup and trained-transfer requests.
Two updates have no trained NCCL broadcast and are rejected for this route.

Copy the selected example, fill `bindings.example.json` as `paths.json` and
prepare within the selected native runtime. Every placeholder is a complete
string value; remove unused bindings when editing the recipe. Runtime/provider
hashes must come from that runtime's actual role receipts.

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" \
  python -m prime_rl.utils.prepare_components \
  --trainer trainer.toml --orchestrator orchestrator.toml \
  --inference inference.toml --deployment deployment.toml --judge judge.toml \
  --bindings paths.json --pin-parent --output /absolute/shared/NEW_PREP
```

For the explicit TP1 judge serving-concurrency experiment, replace
`--judge judge.toml` with `--judge judge-max16.toml` while preparing
`nccl-services-test`. The alternate standalone profile sets `max_num_seqs = 16`,
which bounds sequences scheduled per vLLM engine iteration. It retains the same
judge model binding, BF16 dtype, 4096-token context, TP1/DP1, memory utilization,
and reward consumers. The trainer and policy configs are unchanged. This is a
serving deployment experiment; it may change batching, timing and generated
outputs, and does not establish numerical equivalence. It does not limit dataset
rows, total requests or generated tokens. Extra requests remain subject to the
server's queue and normal request limits.

Inspect `judge.effective.toml` and the actual engine arguments, then validate
startup, a real judge response and owned-process cleanup in the selected runtime
before training. The setting may reduce graph-profiling and cache demand; it
does not guarantee memory fit or throughput. Choose a fresh preparation and
attempt, retaining earlier failed attempts. Omitting `max_num_seqs` leaves the
runtime's vLLM default in effect.

Select `--judge judge-tp2-max16.toml` for the separate TP2/DP1 experiment.
Compared with `judge-max16.toml`, only `parallel.tp` changes to two. The native
deployment reserves four devices per host and assigns the judge the first two;
the trainer, policies, judge context, memory fraction and reward inputs retain
their authored settings. BF16 model dtype includes the native enabled FP32
output-head and router-logit paths; it does not mean uniform BF16 arithmetic.
Retain actual worker rank/device observations, engine arguments, a response and
complete cleanup for the new attempt. TP2 may change numerical results and
timing; neither configuration nor startup establishes parity or workload capacity.

The native read-only `/worker_identity?nonce=HEX` endpoint executes an identity
RPC in each initialized serving worker. Use a fresh 32-character lowercase hex
nonce and retain the response with owned PID/start-time evidence. Native
`prime_rl.inference.worker_identity.validate_workers` joins a local DP1/PP1 TP
group to exact process owners and assigned numeric visibility selectors. The
response records actual distributed ranks, current logical devices, device
properties and available UUIDs. Physical ordinal mappings derive from selectors;
missing UUIDs remain unobserved. This endpoint does not verify resident weights,
numerics or scheduler admission and does not alter serving or reload state.
The liveness timeout bounds the HTTP response wait; it does not cancel an
identity RPC already running in a worker. The process owner still handles
engine shutdown and confirms complete cleanup.

The native worker command, once per node inside the owned step, is:

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" \
  python -m prime_rl.utils.run_prepared /absolute/shared/NEW_PREP \
  --timeout-seconds 3600
```

For `nccl-policy-test`, omit `--judge judge.toml` from preparation. Bind
`TRAINER_ZERO_HOST` to the observed trainer-zero host. Its weight-transfer port
must differ from `PRIME_RL_TRAINER_RDZV_PORT`; both trainer and orchestrator use
the same explicit weight-transfer host, port, timeout and policy world size.
The receiver rank is its endpoint index plus one, independent of physical GPU
number. Each engine must see exactly one GPU at local device zero.
Owned NCCL reload waits up to the authored transport timeout for the sender's
`STABLE` descriptor publication. Drain, ready/go, transfer and completion waits
are separate stages; their combined duration can exceed the reload POST timeout.
The client then reconciles status with a bounded read-only poll and never repeats
the mutation. Set the overall execution budget to cover those stages and teardown.

The example lifetime is an execution budget to replace with an explicit site
budget. Set `PRIME_RL_TRAINER_RDZV_PORT` identically on every worker. Reserve one
Slurm task per node with exact numeric GPU visibility and retain the scheduler
terminal records. Task zero is the trainer; following tasks host policy replicas
in endpoint order; the final task hosts the judge. The first policy task also
owns the CPU orchestrator and completion collection. Policy replicas on one host
use consecutive ports starting at `inference.server.port`. Bind remote URLs to
the actual assigned hosts, and use a reachable wildcard inference listen host.
The judge URL is `http://HOST:8100` without `/v1`; policy URLs end with `/v1`.

The ordinary Hub adapter must understand the extended native schema-2 service
plan before it can consume these handoffs. Updating only its source pin is
insufficient. Preparation, native execution and CPU simulations make no Hub
integration or GPU qualification claim.

Each policy engine independently drains requests before filesystem reloads and
acknowledges permanent closure. Any missing engine, failed service, incomplete
load, missing acknowledgement or failed cleanup fails the run. The judge is
frozen, inventoried separately and receives no policy observation or reload
controls. Its readiness requires an owned listening process and the expected
model ID. Its model inventory is checked again before completion. A completed
run remains unqualified until numerical, checkpoint/export and evaluation checks
for the intended runtime and recipe pass.

NCCL preserves the native tensor stream and startup/final broadcast schedule.
Each transfer writes metadata under `broadcasts/step_N/nccl/UUID`; these files
contain no stored weights. Every receiver validates the parent BF16 schema,
drains requests and publishes readiness before the sender publishes go/abort.
The actual wire buffers are copied to CPU and SHA256-hashed on sender and
receivers; this is full-byte critical-path overhead, with elapsed time retained.
Receivers accept a generation only after synchronization and a matching durable
sender receipt. Any collective failure fails the whole transfer group and the
prepared supervisors terminate every participant; never reuse its communicator.
The completed report adds `transfer_receipts` inventories. NCCL identities never
occupy filesystem checkpoint-content fields. Startup v0 is physical generation
one and cannot count as trained-policy evidence; that requires a joined transfer
after an observed optimizer step.

Multi-policy request-drain is an explicit client opt-in:
`model.client.request_drain_replicas` must equal the deployment's replica count.
Combined prepared runs keep their one-policy boundary. Native preparation pins
separate `inference-N.toml` and `.effective.toml` files for each process; the
launcher applies no per-replica CLI overrides. Prepared service children own
`NO_PROXY=*`/`no_proxy=*`; authored proxy overrides are rejected.

The proposed filesystem experiment drains each engine independently. Replicas
can temporarily serve different generations while an update is in flight;
this is not the historical NCCL fleet barrier. Each request retains its actual
physical generation. The terminal verifier requires every replica to share the
same parent and ordered observed trainer checkpoint sequence. This distinction
is part of the explicit experiment choice above, not a claim of historical
update-timing equivalence.

`deployment.observation_timeout_seconds` is an explicit site budget for the
final journal audit (default 30 seconds). The proposed full example authors
600 seconds; size it from the intended evidence volume and outer execution
budget. It is not a token or row cap, and expiry records a failed attempt.
