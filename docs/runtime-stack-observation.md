# Private runtime stack observations

`prime_rl.utils.runtime_stack` collects read-only facts without importing Torch,
initializing a GPU, executing vendor tools or reading environment variables.
Call `observe_host()` outside the container for OS, kernel, PCI, network and
exposed module facts. Call `observe_process()` inside each actual worker for
its own mapped ELF backing-file identities.

The standalone entrypoint needs only the Python standard library:

```bash
uv run --no-project python src/prime_rl/utils/runtime_stack.py host > host.json
uv run --no-project python src/prime_rl/utils/runtime_stack.py process > process.json
```

Keep these reports private: they retain paths, PIDs and device identifiers.
The process CLI observes the CLI process itself. It cannot inventory a parent
trainer or sampler. Native worker hooks, durable event joins, per-rank coverage
and Hub pre-container host binding are not implemented by this collector.
OS identity remains unknown without nonempty `ID` and `VERSION_ID`. Library
coverage remains unknown when no mapped ELF backing object was observed.

Library hashes describe the opened mapped backing object after checking its
device/inode and before/after file metadata. Deleted or replaced mappings remain
unknown unless the backing object can be resolved. These are not resident-code
attestations or evidence that a GPU kernel executed. Non-ELF mapped files are
not hashed. No environment values, raw mount options or file bodies are saved.

Firmware, selected transport, allocation/device use and caller namespace remain
unknown where the collector has no proof. Interface presence or link state does
not establish Slingshot use. A one-node run cannot qualify inter-node fabric.
These facts do not create a reusable runtime fingerprint or grant qualification;
those require versioned matching policy, complete worker bindings and the
relevant native numerical/distributed checks.

Focused CPU checks avoid the GPU cleanup fixtures in the general test suite:

```bash
PYTHONPATH=src uv run --no-project --with pytest python -m pytest \
  --confcutdir=tests/unit tests/unit/test_runtime_stack.py
```
