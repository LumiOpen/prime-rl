# Run a frozen stock-async diagnostic

Use this entrypoint for the bounded four-update Prelude transfer diagnostic. It
keeps a recipe's native trainer, orchestrator and inference TOMLs together with
the exact code, runtime and input identities used by an attempt. The execution
adapter supplies a container and allocation; Prime-RL owns the child processes,
completion checks and cleanup.

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.async_run prepare \
  --recipe /recipes/prelude-async --bindings /site/bindings.json --output /runs/attempt-a
uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.async_run run --prepared /runs/attempt-a/prepared
uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.async_run audit --prepared /runs/attempt-a/prepared
```

The site environment supplies `RUNTIME_PYTHON` and the active checkout's Python
search paths. Preparation automatically hides controller GPUs. The native
checkout must be clean, its submodules initialized, and its commit must match the
recipe's `native_revision`. Preparation creates a read-only source snapshot and
checks one representative prompt from each math arm. It records input hashes,
runtime artifact hashes, Python and uv executables, package versions, resolved
role configurations and template evidence. Subsequent commands dispatch to that
frozen source even when the developer's checkout has changed.

Run inside the allocation with enough time for input hashing, four optimizer
updates, checkpoint writing and cleanup. Keep outer scheduler/cgroup containment.
Keep the allocation's inherited `ROCR_VISIBLE_DEVICES` (ROCm) or
`CUDA_VISIBLE_DEVICES` (CUDA) visible to the public command. It checks those
selectors against the bindings, records them, then hides the controller's devices.
Each attempt needs a new output directory; failed attempts remain available for
inspection. Audit rechecks the retained evidence without rerunning training.

## Recipe and site bindings

`recipe.json` names three native TOMLs and a parent checkpoint manifest. The
manifest includes the exact checkpoint members/hashes, repository/revision and
expected EOS/thinking-end token IDs. `${POLICY_MODEL}`, `${DATA_MATH_EN}` and
`${DATA_MATH_FI}` replace whole TOML values. Other scientific settings stay in the
TOMLs; the execution binding changes only output paths, listener ports and
observation logging.

The bindings schema is `prime-rl-stock-async-bindings-v1`:

| Section | Contents |
| --- | --- |
| `paths` | Absolute local parent-model and two dataset snapshot paths. |
| `runtime` | Absolute `python`, immutable image/overlay `files` as a list of paths, and read-only dependency directories in `pythonpath`. Preparation computes the identities. |
| `execution` | `site`, `backend` (`rocm` or `cuda`), `visible_devices`, `devices`, `ports`, `environment`, `timeout_seconds`, and `observation_timeout_seconds`. |

`visible_devices` lists the selectors exposed by the allocation. `devices` maps
`trainer` to four **indices into that list**, and `policy-0`/`policy-1` to one index
each. The indices must be distinct. For example, with selectors `['6', '3', '1',
'5', '7', '2']`, trainer indices `[0,1,2,3]` mean physical selectors `6,3,1,5`;
policy index `[4]` means selector `7`. ROCm receives logical HIP/CUDA masks after
this mapping. Do not pre-map indices a second time.

`ports` contains two `policy` ports, two `rpc` ports and one `broadcast` port.
`environment` supplies network and runtime/cache settings; it cannot replace
source imports, device placement or diagnostic arithmetic controls. The maximum
run deadline is 14,400 seconds; the checkpoint observation deadline is at most
1,800 seconds. Originals and input snapshots should be mounted read-only by the
execution adapter.

## Recover from the interval checkpoint

The diagnostic retains step 2 for a bounded recovery through updates 3 and 4:

```bash
uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.async_run resume \
  --from /runs/attempt-a/prepared --output /runs/attempt-b
uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.async_run run --prepared /runs/attempt-b/prepared
uv run --no-project --offline --python "$RUNTIME_PYTHON" python -m prime_rl.utils.async_run audit --prepared /runs/attempt-b/prepared
```

From `resume` through the resumed `audit`, the execution adapter must keep the
prior step-2 trainer directory and orchestrator Progress directory mounted read-only. Input model and
dataset snapshots also need read-only mounts. The command never changes the old
attempt. It makes independent checkpoint copies, disables cleanup of the copied
seed, and uses the observed-load contract described in
[async-checkpoint-resume.md](async-checkpoint-resume.md).

Recovery currently starts from a completed fresh four-update attempt, not an
arbitrary interrupted checkpoint or a second recovery. Five matched loaded-state
receipts must precede resumed work. Startup policy-v2 transfer and final artifacts
have separate checks.

## Evidence and limits

The attempt contains read-only `source` and `inputs`, a `prepared` plan, and
`output/operator/result.json` with native role logs and owned-process receipts.
Completion requires all four optimizer updates, stable token exports from all four
trainer ranks, DCP metadata-referenced payload ranges, final HF artifacts, native
rollout traces and exact terminal/cleanup evidence. Recovery expects updates 3/4.

All results remain **diagnostic and unqualified**. Artifact hashes and orderly
completion do not establish training/inference numerical agreement, HF export
equivalence, RNG/source-cursor restoration or exact asynchronous trajectory replay.
The scientific baseline retains stock Poro arithmetic and monitoring behavior.
Separate qualification evidence is needed before a serious training campaign.

## Runtime import setup

The site template normally supplies this setup once. For a clean initialized
checkout used directly inside an existing runtime, the equivalent bootstrap is:

```bash
export NATIVE_SOURCE=/path/to/prime-rl
export RUNTIME_PYTHON=/path/to/runtime/bin/python
export RUNTIME_DEPENDENCIES=/opt/prime-deps
export PYTHONPATH="$NATIVE_SOURCE/src:$NATIVE_SOURCE/packages/prime-rl-configs/src:$NATIVE_SOURCE/deps/pydantic-config/src:$NATIVE_SOURCE/deps/renderers:$NATIVE_SOURCE/deps/verifiers"
for source_env in "$NATIVE_SOURCE"/envs/*; do
  if [ -d "$source_env" ]; then PYTHONPATH="$PYTHONPATH:$source_env"; fi
done
export PYTHONPATH="$PYTHONPATH:$RUNTIME_DEPENDENCIES" PYTHONDONTWRITEBYTECODE=1
```

Use the same read-only dependency directories in `runtime.pythonpath`; separate
multiple directories with colons in `RUNTIME_DEPENDENCIES` and with list entries
in the bindings. This selects imports without installing into or syncing a project
virtual environment. After preparation, native dispatch replaces the checkout
paths with the attempt's frozen source paths.

Live listener and process observations belong to the host recorded in the run's
execution context, with scheduler job/step environment when present. Audit checks
those retained receipts and artifacts; it does not use a caller's local `/proc`
or network ports to infer that processes on another machine have stopped.
