# Recover a retained native checkpoint

Prepared recovery creates a fresh schema-2 native BF16 NCCL attempt from one
explicit retained interval. It restores the model, ordinary AdamW state,
scheduler, trainer Progress, trainer RNG and orchestrator TrainSource state.
In-flight rollouts and dispatcher buffers are discarded. Work after the selected
checkpoint may be replayed; this is not bitwise replay of an asynchronous run.

The supported source boundary is a fixed trainer rank roster and topology,
fixed TP1/DP1 policy roster, ordinary AdamW without CPU offload, optional owned
frozen rubric judge, no evaluation, and owned finite nonempty training
environments. Every trainer rank saves and restores its own RNG and state
evidence through collective native DCP. CPU checkpoint proofs do not qualify
GPU FSDP loading, NCCL, model fit or numerical behavior.

Use the explicit example in
[`configs/recovery/native-small-model`](../configs/recovery/native-small-model)
for a model that fits one trainer device, or
[`configs/recovery/prelude-services`](../configs/recovery/prelude-services)
for four trainer ranks, two isolated policy receivers and one frozen judge.
Its `deployment.toml` reserves four devices on each of three distinct hosts,
keeping trainer, policy and judge tasks separate. It preserves
the Prelude services science and FP32 optimization/reduction defaults. Both
examples have eight updates and a checkpoint interval of three. Selecting
step three leaves five updates in the new attempt. The original total horizon
must stay unchanged, with at least three remaining updates; five is recommended
to leave the ordinary lag gate before the final-batch exemption. Startup at
retained step N has zero optimizer updates in the new attempt and cannot count
as trained-policy evidence. Completion still requires a real request from a
subsequent trained transfer.

For an eight-GPU single-node deployment, select
`configs/recovery/prelude-services/deployment-single-node.toml` and the existing
`judge-tp2-max16.toml`. This keeps four trainer ranks and two policy receivers,
with the TP2 judge on the remaining two devices. Bind policy URLs to loopback on
consecutive HTTP ports (`base`, `base + 1` matching `inference.toml`), bind the
judge URL to a distinct loopback port, and bind `TRAINER_ZERO_HOST` to the assigned
node (see [component preparation](component-preparation.md#run-all-components-on-one-node)
for slot and port rules). Use the same prepare, stop, seal and recovery workflow
below, launching one prepared worker on the allocated node. One supervisor
owns every component; no nested allocation or separate recovery implementation
is needed. Model fit, serving numerics and NCCL still require GPU qualification.

Prepare a fresh source attempt under the selected deployment. Capture and restore
must use identical topology, science, source and runtime; an existing separated
attempt cannot be resumed as a single-node attempt. Single-node seals retain the
exact trainer rank, component GPU-slot and service roster alongside the ordinary
full-state checkpoint evidence. Endpoint placement may change within the allowed
network fields. Keep the inference DP-RPC base port unchanged on restore;
derived DP-RPC configuration remains fixed across recovery.

## Prepare a recovery-capable source attempt

Keep authored `ckpt.resume_step = "None"` in both components. Author the same
positive `ckpt.interval`, `keep_last = "None"` and `keep_interval = "None"` in
trainer and orchestrator. Full state and the normal final export are required;
no skip flags or weights-only saves are accepted. These settings retain every
checkpoint until the operator has sealed the desired stopped attempt.

Copy and fill `recovery-inputs.example.json`. Each environment's resolved name
must have explicit local `source_roots`, `data_roots`, `data_identity` and a
nonempty `attestation`. Canonical absolute roots are byte-inventoried; declare
the installed environment source and all relevant local inputs, including local
exclusion files. Use `data_identity = "verified_local_bytes"` only when actual
local data files are declared. Use `"caller_attested"` for generated or remote
inputs whose bytes cannot be retained locally. Inventory coverage and its
association with the environment are always caller-declared, even when every
declared byte is verified. Runtime module identity alone does not inventory
installed environment packages. Exact server `info()` values and task counts
are captured and must match on restore.

An exclusion file is one JSON object mapping environment names to lists of task
indices. An intentional empty set is `{}`, not an empty file or JSON list.
`--pin-parent` preparation and pre-launch validation use the actual
orchestrator loader before model inventory or GPU launch. Keep the exclusion file
in the recovery declaration as well; parsing alone does not pin its identity.

```bash
uv run python -m prime_rl.utils.prepare_components \
  --trainer trainer.toml --orchestrator orchestrator.toml \
  --inference inference.toml --deployment deployment.toml \
  --bindings paths.json --pin-parent --recovery recovery-inputs.json \
  --output /absolute/shared/new-source-attempt
```

For eight-GPU single-node `prelude-services`, pass
`--deployment deployment-single-node.toml --judge judge-tp2-max16.toml` on both
capture and restore.

Preparation writes pinned `recovery.json` and `plan.recovery` into the handoff.
For the services example also pass `--judge judge.toml` to both preparations.
For the separate recovery TP2/max16 experiment, select
`configs/recovery/prelude-services/judge-tp2-max16.toml` with `--judge` before
capturing the source attempt, and pass that same judge file on restore. The
recipe still authors eight updates and interval three; seal step three for five
remaining updates. Step six leaves only two and is ineligible. This optional
profile changes judge TP from one to two and sets `max_num_seqs = 16`; DP stays
one. In the separated three-host layout, the judge uses two of its four reserved
devices; in `deployment-single-node.toml`, it uses both `num_rm_gpus = 2` slots.
Model dtype remains BF16
with the native enabled FP32 head/router paths. Batching and parallelism may
change timing and outputs; CPU preparation does not qualify GPU fit or parity.

Freeze the combined native source and runtime before the fresh source attempt.
Capture and restore must use the same source, runtime, judge configuration,
parents and science. A checkpoint captured with another source or TP1 judge
cannot be used to introduce TP2 during recovery. Keep the five-update services
qualification input separate. Retain actual judge worker identity, response and
cleanup evidence for each GPU attempt using the
[services workflow](../configs/prelude/run3-services/README.md).

Normal prepared execution owns the reserved `PRIME_RL_PREPARED_RECOVERY` control;
do not author or inherit it. Each interval emits launch-bound trainer and
orchestrator checkpoint receipts only after their save succeeds. Trainer capture
collectively saves DCP, writes one RNG sidecar per rank, then synchronizes before
committing the complete shared inventory. Every rank emits a distinct durable
checkpoint receipt. Repeated hashing reads
all retained bytes and adds synchronous I/O; no performance claim is made.
The orchestrator snapshots Progress before the thread hop and never replaces
an existing recovery snapshot. Its forced-exit cleanup does not overwrite an
interval checkpoint.

## Seal a stopped interval and prepare a new attempt

Wait for every owned component to stop and for every task to publish its
`lifecycle.json`, including process ownership and successful cleanup. Sealing
requires a failed/incomplete run-completion report, exact launch and preflight
records, and stopped evidence for the entire source roster. Hard node loss
without those records is unsupported. A checkpoint directory or a `STABLE`
marker alone is insufficient.

For a planned interruption, wait for every trainer rank's durable checkpoint
receipt and the orchestrator's receipt for the selected interval. Verify the
live coordinator supervisor's PID, start time and scheduler step before sending
SIGTERM to that supervisor. Other tasks detect its failure and clean their owned
trees. Later in-flight work may already have begun; select the explicit retained
interval after cleanup. Interrupting the scheduler launcher itself bypasses this
native protocol. Single-node runs have one supervisor and no peer tasks; send
SIGTERM to that sole supervisor.

Once the shared launch roster exists, failed workers retain their signal handlers
while cleanup finishes. The coordinator waits for validated lifecycle receipts
and atomically publishes the final failed report before any peer returns failure
to the CLI. An already stopped lifecycle remains immutable when a later peer
failure arrives. Cleanup errors or missing receipts remain failed, unqualified
outcomes; release from the wait does not establish seal eligibility. SIGKILL,
OOM, node loss, blocked storage and allocation expiry are outside this guarantee.

Allow time after the native lifetime for local cleanup and failure finalization.
For task i with n commands, the local code budget is C_i = 27n seconds. After
local cleanup the coordinator waits B = max(180, max(C_i) + 60) seconds; each peer
waits B + C_coordinator + 60. The three-host services recipe has C_coordinator =
81, B = 180 and peer wait 321 seconds. Including a 30-second failure-detection
allowance gives a nominal 432-second envelope. A single-node supervisor follows
its own command count (`C = 27n`) and coordinator finalization budget, with no
peer wait. Admit scheduler headroom from
measured cleanup and storage behavior; these code budgets cannot bound blocked
kernel or filesystem operations. Retain scheduler kill-on-bad-exit as a backstop.

```bash
uv run python -m prime_rl.utils.checkpoint_recovery \
  /absolute/shared/new-source-attempt --step 3 \
  --output /absolute/shared/sealed-step-3.json

uv run python -m prime_rl.utils.prepare_components \
  --trainer trainer.toml --orchestrator orchestrator.toml \
  --inference inference.toml --deployment deployment.toml \
  --bindings new-placement-paths.json --pin-parent \
  --recovery /absolute/shared/sealed-step-3.json \
  --output /absolute/shared/new-recovered-attempt
```

There is no implicit latest step or same-output resume. Both role configs retain
`resume_step = None`. The native control selects explicit retained paths, read
through the checkpoint managers' `load_from_path` methods; all new saves go to
the new output tree. No checkpoint copies or links into a writable destination
are created. Preserve the stopped source and all earlier retained source chains.

Native source, runtime, parent, scientific settings, environment inputs, roster,
checkpoint interval and total horizon must match. The explicit placement
allowlist covers output paths, NCCL host/port, client endpoints, server host/port
and network interface bindings. The owned rubric judge's `rm_server_url` may
follow its new placement; its model bytes, model configuration and every other
environment argument remain fixed. Changing model, world size, optimizer settings,
seed, reward/data recipe, retention or horizon fails preparation. New observation
IDs, engines and communicators are required by ordinary prepared ownership.

The seal checks full-state DCP metadata and each referenced storage extent,
every trainer rank's receipt and RNG, the orchestrator receipt, frozen judge
parent bytes and stopped source ownership across every trainer/policy/judge task.
Missing, duplicated or mixed-rank commitments cannot be sealed.
Launch, post-load and completion revalidate the retained bytes and derive the
manifest again from the stopped source evidence. Missing or altered artifacts
fail; historical HF weights without optimizer/scheduler/Progress/RNG/TrainSource
state cannot be converted into a recovery checkpoint.

## Restored evidence and limits

The native trainer load kind is `native_trainer_restored_checkpoint` at step N.
Every rank's loaded Progress step, scheduler epoch and all nonempty AdamW state
steps must equal N. DCP deduplicates Progress, while native packed token counters
can differ by rank. Distributed saves therefore retain each rank's full Progress
alongside its RNG in the pinned sidecar. After checking the DCP completed step,
restore loads that rank's actual persisted Progress and verifies it against the
rank receipt. Counter calculations and ordinary metric semantics stay unchanged.
Python, NumPy, torch CPU and local CUDA RNG restore immediately before the resumed
loop, after model/runtime/provider/dataloader setup. Only checkpoint RNG state at
that boundary is claimed. Other orchestrator RNG, vLLM sampling RNG and GPU
determinism are not restored or established.

TrainSource restore validates exact version, seed, task roster/counts, task-order
permutations or allowed first-epoch exclusion subset, cursors, epochs and RNG.
It raises instead of using the ordinary warning-and-reset fallbacks. Both ordinary
and recovery-enabled trainer interval checkpoints include the completed step's
token/sample totals; metric arithmetic and final totals are unchanged. Orchestrator interval
Progress retains its native `step = N+1` and its existing telemetry-save timing;
its counters are not a recovered lifetime total.

Completion joins optimizer/token/native evidence for N+1 through the original
`max_steps`, every trainer rank's restore receipt, the orchestrator restore,
final saves and normal terminal closure. Rank zero alone owns policy transfers;
its startup transfer follows its restore, and each rank's updates follow that
rank's restore. Fresh policy and judge processes reuse no service buffers. The
report adds `recovery`; `updates.steps` remains the original absolute horizon,
with `updates.first_step` and `updates.attempt_updates` identifying this attempt.
The report stays unqualified. Fresh attempts without recovery retain their
existing report shape.

The distributed CPU proof uses four Gloo ranks and sharded DTensor model/AdamW
state in separate save/load process groups, native checkpoint and scheduler
methods, per-rank RNG and continued-update comparison. A failed prepared
supervisor fixture exercises owned trainer children, two policy readiness
providers and a judge readiness provider, then restarts fresh processes. These
are explicit CPU providers, not the full GPU trainer or real inference models.
GPU FSDP/meta initialization, ROCm/CUDA RNG, native provider installation and
NCCL transfers still require site qualification. Rehashing all retained bytes
at verification adds synchronous I/O proportional to the checkpoint and retained
chain size; no checkpoint/restart latency or throughput guarantee is made.
