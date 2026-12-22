# Managed Run 3 services

These native schema-2 examples exercise a frozen rubric judge and independent
TP1/DP1 policy replicas. They require explicitly provisioned local assets, a
pinned runtime and an existing homogeneous Slurm step. They do not allocate
nodes, download data or qualify a new model/runtime/layout.

| Example | Purpose | Layout and science |
| --- | --- | --- |
| `bounded-test/` | Service/runtime test, not a learning result | 3 hosts with 2 assigned GPUs each: 2 trainer ranks, 2 policies on one host, one TP1/DP1 judge. Two updates, context 2048, batch 16/group 4; English math and thinking judge arms only. |
| `full-fresh-filesystem/` | Proposed full reward-mix experiment, not a historical replay | 6 hosts with 8 assigned GPUs each: 8 trainer ranks, 32 policies on 4 hosts, one TP1/DP8 judge. Run 3d's 150 updates, context 32768, batch 1024/group 8 and nine reward arms. |

The full example explicitly replaces historical NCCL with filesystem
`request_drain` and `resume_step=-1` with a fresh output. Selecting the exact
Run 2 global-300 HF weights preserves that weight ancestry but does not restore
optimizer state; selecting SFT v3 starts a different lineage. The parent is never
selected automatically. Numerical controls come from ordinary native BF16.
The separate judge settings are an authored proposal derived from the retained
launcher, not recovered exact Run 3d judge configuration. `PROVENANCE.json`
records these changes. **Confirm this experiment choice before site execution.**

NCCL and resume remain explicitly unsupported by schema-2. Passing CPU
preparation does not establish 32K fit, numerical parity or support for all
multi-turn/truncation observation cases. The full example must pass those
native checks before it can be called ready for the intended run.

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

The native worker command, once per node inside the owned step, is:

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" \
  python -m prime_rl.utils.run_prepared /absolute/shared/NEW_PREP \
  --timeout-seconds 3600
```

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
