# Prepare separate RL components

Use the component preparer when your deployment launches the trainer and
orchestrator independently. It validates both through their native configuration
classes and preserves their declared weight-broadcast transport and world size.

```bash
uv run python -m prime_rl.utils.prepare_components \
  --trainer trainer.template.toml \
  --orchestrator orchestrator.template.toml \
  --bindings /private/bindings.json \
  --output /private/new-preparation
```

Bindings are a JSON object such as `{"POLICY_MODEL": "/models/my-checkpoint"}`.
Templates use complete string values such as `name = "${POLICY_MODEL}"`.
Values are serialized as TOML strings; no shell or environment expansion runs.
Missing, unresolved and unused bindings are errors.
Placeholders are intended for string fields; native schema parsing still applies.
This preparer requires identical trainer/orchestrator model names and sequence
limits, even where lower-level native APIs permit special cases.

The new output contains the original templates, normalized bindings, bound component
configs, effective configs with native defaults, and `handoff.json` with their
hashes. The trainer points at `run/`, and the orchestrator at `run/run_default/`,
following the native component layout. These paths do not yet exist. Existing
preparation directories are never overwritten. An interrupted preparation can
be retained for diagnosis and retried under a new name.

This is a configuration check. It does not inspect checkpoint bytes, download
datasets, load a model, connect to inference/judge endpoints or launch a job.
The report lists those pending checks. Complete their site/runtime validation
before using `trainer.toml` and `orchestrator.toml` with the native component
entrypoints. Additional CLI/environment overrides need new validation; the
report does not prove which configuration a later process actually used.

The templates cannot set `output_dir` or an external checkpoint directory.
The historical `resume_step = -1` setting is retained: native code starts fresh
when no checkpoint exists and selects the latest checkpoint if that run output
is reused. Preparation does not verify or authorize that later resume. For an
interrupted existing run, inspect its state and use the native resume workflow.
Positive resume steps require that existing-run path and are refused here.

No combined `RLConfig` is constructed, since it can rewrite explicit NCCL
settings. `handoff.json` is written last; a directory without it is incomplete.

## Run all components on one node

Pass the same component configs plus `--inference`, `--deployment` (and `--judge`
when used) with native single-node counts:

```toml
type = "single_node"
gpus_per_node = 8
num_train_gpus = 4
num_infer_gpus = 2
num_rm_gpus = 2
```

This reserves eight devices and assigns slots 0–3 to four trainer ranks, 4 and 5
to two independent TP1/DP1 policy servers, and 6–7 to the owned judge. The
orchestrator uses no GPU. Slots index the scheduler's assigned device list;
they are not physical GPU ordinals. Omit `num_rm_gpus` when no judge is supplied.
When present, it must equal the judge's TP×DP. Unused trailing slots remain idle.

The preparer retains the explicit device map in `handoff.json`. Policy endpoints
and the judge endpoint must use loopback. Replica `i` (0-indexed) uses `base + i`
for its HTTP and DP-RPC ports from the inference config; resolved values appear in each
`inference-N.toml`. Every policy has its own replica file, including a single
policy. The policy, judge and NCCL ports must be distinct; the launcher also
checks the trainer rendezvous port. NCCL still uses an explicit address for the
assigned host.

Run one ordinary prepared worker on the allocated node. Its supervisor owns
all component processes, their disjoint device selections and one complete task
lifecycle. This changes placement only; it does not change model, data, trainer
world size, receiver count or judge settings to make a recipe fit.
