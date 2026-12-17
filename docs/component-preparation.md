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
