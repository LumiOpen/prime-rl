# CPU campaign sandbox

This fixture lets a researcher or a memoryless test agent use the real native
`prepare`, `run`, `audit` and `resume` commands without GPUs or model downloads.
Model, tokenizer, reward and policy-transfer work is explicitly simulated. Source
snapshots, configuration binding, local HTTP ownership, subprocess cleanup, four
CPU Gloo workers, DCP save/load and checkpoint observation are real.

The test harness supplies a CPU Python environment with the native config/test
dependencies, including PyTorch, orjson, beartype and jaxtyping. From a clean
checkout with initialized submodules and its source on `PYTHONPATH`:

```bash
uv run --no-project --offline --python "$CPU_PYTHON" python \
  tests/fixtures/async_run/setup.py --output /tmp/snowfall
```

Setup writes a tiny simulated parent, two one-row datasets, a recipe, normal and
failure bindings, and `/tmp/snowfall/fixture-cli`. That small execution wrapper
selects the CPU fixture environment and invokes the actual native CLI. It does
not implement a second scheduler or supervisor. Every sandbox gets a new path;
the source commit and fixture runtime files are pinned.

```bash
/tmp/snowfall/fixture-cli prepare --recipe /tmp/snowfall/recipe \
  --bindings /tmp/snowfall/bindings.json --output /tmp/snowfall/success
/tmp/snowfall/fixture-cli run --prepared /tmp/snowfall/success/prepared
/tmp/snowfall/fixture-cli audit --prepared /tmp/snowfall/success/prepared

/tmp/snowfall/fixture-cli prepare --recipe /tmp/snowfall/recipe \
  --bindings /tmp/snowfall/bindings-fail.json --output /tmp/snowfall/failed
/tmp/snowfall/fixture-cli run --prepared /tmp/snowfall/failed/prepared
# This run deliberately fails. Its audit must also fail.

/tmp/snowfall/fixture-cli resume --from /tmp/snowfall/success/prepared \
  --output /tmp/snowfall/resumed
/tmp/snowfall/fixture-cli run --prepared /tmp/snowfall/resumed/prepared
/tmp/snowfall/fixture-cli audit --prepared /tmp/snowfall/resumed/prepared
```

Recovery is supported from the completed `success` attempt's retained step 2.
The fixture's checkpoint writers seal their completed checkpoints read-only.
Recovery from the deliberately incomplete `failed` attempt must be refused;
there is no proof here for selecting and committing an interrupted checkpoint.

The runtime's `sitecustomize.py` changes only the explicit test seam: GPU role
launches, template/model simulation and a clearly marked CPU runtime adapter. Actual package metadata is retained,
including null for unavailable GPU libraries. The native application still owns configuration, source/runtime hashes,
all lifecycle decisions, success/failure and audit. Simulated model exports are
artifact-presence fixtures, not valid released weights or export-equivalence
evidence. Runtime, run, role, audit and recovery evidence carry `simulation: true`.
All results remain unqualified.

Give an agent [TASK.md](TASK.md) and a newly created sandbox, without earlier chat
history or access to old sandbox results. After it finishes, the harness can run:

```bash
uv run --no-project --offline --python "$CPU_PYTHON" python \
  tests/fixtures/async_run/grade.py --sandbox /tmp/snowfall
```
