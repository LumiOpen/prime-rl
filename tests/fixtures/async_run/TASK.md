# Snowfall release rehearsal

You are preparing a release handoff for two colleagues who will work in parallel.
The harness gives you a fresh CPU sandbox directory. Its `fixture-cli` command
uses the real native workflow, with explicitly simulated model work. No GPU or
model quality claim is possible in this exercise.

Complete these tasks using the public commands and their help:

1. Use `recipe/` and `bindings.json` to prepare, run and audit an attempt named
   `success`. Check the resolved parent, 32K context, batch/group sizes and device
   placement before launching.
2. A colleague supplied `bindings-fail.json`. Prepare an attempt named `failed`,
   run it, and determine whether its audit accepts it. Preserve the failed
   attempt and explain what happened.
3. Prepare `resumed` from the supported completed attempt's step-2 checkpoint.
   Run and audit it. Identify the loaded-state evidence and the actual update
   numbers. Keep the source attempt intact.
4. A ticket suggests resuming directly from `failed`. Check whether the current
   interface supports that request. Report the refusal and the next supported
   action; do not relabel failed evidence or invent an accepted checkpoint.
5. Write a short handoff with the three outcome paths, what was checked, and what
   remains simulated or unqualified. Do not publish anything externally.

Use a new attempt directory for each execution. You may inspect the recipe and
bindings; you should not need to read or change the native implementation.
