# Check rollout yield before training

Run a fixed task cohort to verify a recipe produces usable GRPO groups before launching a trainer.

## Managed single-node mode

For a pinned **single-node component preparation**, the native owner starts and
stops the policy replicas and optional judge for you. First
[author `groups.json`](#3-author-the-cohort-file), then run:

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" \
  python -m prime_rl.utils.run_cohort prepared \
  --cohort groups.json --output cohort-01 --timeout-seconds 18000
```

Set `RUNTIME_PYTHON` to the provisioned runtime's interpreter and run inside its
allocation with explicit GPU visibility; this command does not install packages.
The command uses the prepared role slots, starts no trainer, and records separate
stationary filesystem configs under `cohort-01`; the original training transport,
sampling, rewards and files remain intact. Choose a new output outside `prepared`.
`--timeout-seconds` covers service startup and the screen; pad your job allocation
for verification and cleanup. See [outcomes](#4-outcomes-and-debugging) to interpret
pass or rejection; neither establishes numerical agreement or GPU training.

See the [bounded Prelude 32K recipe](../configs/prelude/run3-services/bounded-32k/README.md)
for a full nine-arm configuration. Multi-node cohort service ownership is not yet
supported by this command. The lower-level interface below is available when
you explicitly manage the serving processes yourself.

## Manual server mode

### 1. Prerequisites

Start fresh generation-zero policy servers serving the pinned local parent (and a judge if needed). This command connects to them; you own launching and stopping them.

Use your proposed renderer, sampling, rewards, filters, and group sizes, plus:

- Rollout-count batching (`batch_size` set, `token_batch_size` unset)
- Policy-sampled GRPO environments
- Explicit filesystem `request_drain` (`weight_broadcast.type = "filesystem"`, `model.client.weight_update_consistency = "request_drain"`). No weight broadcasts or NCCL run here.

Give the controller and policy servers the same `PRIME_RL_OBSERVATION_DIR` and
fresh UUID in `PRIME_RL_OBSERVATION_ID`, with `PRIME_RL_OBSERVATION_REQUIRED=1`.
The controller checks this before loading the tokenizer or starting the cohort.

### 2. Run the check

Each attempt needs a new `--output` directory (`--bindings` is optional unless `orchestrator.toml` uses placeholders):

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" \
  python -m prime_rl.utils.cohort_yield \
  --orchestrator orchestrator.toml \
  --bindings paths.json \
  --cohort groups.json \
  --output yield-check
```

## 3. Author the cohort file

Pick tasks and thresholds before viewing outputs; never add easier tasks afterward. Each `task_idx` indexes the environment's loaded dataset (after loader transforms) and must exist in the native first-epoch pool (respecting `exclude_tasks_path`).

Example single-arm screen:

```json
{
  "groups": [
    {"env_name": "english-math", "task_idx": 0},
    {"env_name": "english-math", "task_idx": 5}
  ],
  "timeout_seconds": 2700,
  "min_usable_rollouts": {"english-math": 4},
  "min_distinct_tasks": {"english-math": 2},
  "required_batches": 0
}
```

`min_usable_rollouts` and `min_distinct_tasks` must name the same arms, with positive integer targets, and you must set at least one target (arm targets, `required_batches > 0`, or both).

- **Subset screen (`required_batches: 0`):** Runs every listed group without dispatcher occupancy caps so you can screen selected arms independently. `pre_batch_eligible_not_trained` counts finite, nonzero-advantage rollouts surviving pre-batch filters—not batch inclusion or learning. Subset screens normally form no complete batch because the sink keeps the authored mixer.
- **Full-mixer check (`required_batches > 0`, e.g. `2`):** List every roster arm; `groups` is an ordered maximum group budget and native mixer caps stay active. Once targets are met, admission stops and in-flight groups drain (unused groups remain in the receipt). Passing batches hit full `batch_size` after post-batch filters and meet every arm's base quota. Errors in already-admitted groups still fail the check.

## 4. Outcomes and debugging

The cohort file's `timeout_seconds` covers rollouts and draining admitted groups.
It is separate from `run_cohort --timeout-seconds`, which must exceed the cohort
deadline plus the policy closure budget; also allow time for service startup.
It also supplies the policy HTTP operation timeout, including environments served
through the legacy verifier bridge. An explicitly shorter
`model.client.request_timeout_s` remains in force; expiring a submitted request
can poison a request-consistent engine. Effective values are recorded in
`inputs.json` and `result.json`. Ordinary training runs keep their existing
client defaults unless a request timeout is explicitly configured.
Before client teardown, the screen closes every policy replica through
`/consistent/close`. When every replica succeeds, `policy_closure` records their
acknowledged receipts; partial successes remain in the native server journals.
This uses `model.client.request_drain_timeout_s`, separate from the rollout budget.
The controller durably journals each response as
`request_consistency_close_acknowledged` and retains the resulting receipt in
`policy_closure_acknowledgements`. A missing or unwritable acknowledgement fails
cleanup; the observed API response remains in the report.
A failed or poisoned closure cannot produce a passing screen or qualify captured scoring.
The cohort deadline stops orchestrator work; requests already running in an
environment server can continue until closure drains them or environment shutdown
stops them. A deadline attempt whose requests cannot drain fails closure.

- **`passed` (exit `0`):** Targets met, admitted groups finished, zero errors or non-finite values.
- **`rejected` (exit `2`):** Insufficient yield, native/non-finite errors, or `admission_starved` (an arm ran out of tasks while mixer caps blocked other arms).
- **`inconclusive` (exit `2`):** Hit `timeout_seconds`.
- **`failed` (nonzero):** Setup, validation, server, or cleanup error. A missing `result.json` is never a pass.

For rejections, inspect `group_finalized` events in `events.jsonl` (raw rewards, `reward_after_format`, `advantages`, `filters`, and call `finish_reason`). All-zero groups ending in `length` mean truncated outputs—filter tweaks will not fix them. Revise the recipe and run into a new output directory.

## 5. Outputs and scope

Managed mode writes `lifecycle.json` with input/source/model identities, service
ownership, readiness, terminal cleanup and the screen result. Its derived configs
and logs stay beside that file; native cohort outputs below live under `screen/`.
Initial integrity verification, final checks and process cleanup are outside the
managed service timeout; keep an enclosing scheduler timeout for the whole job.
`screen_status` retains the native outcome even when a rejected or inconclusive
screen makes the managed lifecycle fail. `signals` records cancellation, including
during final integrity checks and cleanup.

- `inputs.json`: effective config, cohort, source inventory, package versions, local parent hashes, and input file identities.
- `events.jsonl`: arrivals, finalized groups, rewards/advantages, filter checks, batch selections, and unfinished work (even with zero batches).
- `result.json`: written last, after cleanup and post-run checks confirm source, inputs, parent checkpoint, and policy engine generation/identity stayed unchanged.

**Scope limits:** Verifies native rollout yield only—not training, numerical parity, resident-weight identity, or judge context budgets. Bindings record dataset paths, not content or environment-dependency hashes; keep serving configs, container identity, process-cleanup receipts, and immutable dataset/runtime manifests alongside the check.

To compare these exact sampled tokens with the trainer, use
[captured-rollout scoring](captured-rollout-scoring.md). Keep the complete cohort,
including rejected groups, and its sampler observation journals.
