"""Record resolved sampling controls without changing generation behavior."""

import dataclasses
import hashlib
import json
from pathlib import Path

SAMPLING_FIELDS = (
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "repetition_penalty",
    "frequency_penalty",
    "presence_penalty",
    "min_tokens",
    "logit_bias",
    "allowed_token_ids",
    "bad_words",
    "structured_outputs",
    "extra_args",
    "thinking_token_budget",
    "repetition_detection",
    "n",
    "logprobs",
    "prompt_logprobs",
    "max_tokens",
    "seed",
    "stop",
    "stop_token_ids",
    "ignore_eos",
    "logprob_token_ids",
)


def resolved_sampling(params, logprobs_mode, handler):
    """Keep unknown settings visible; observing them must not restrict ordinary use."""
    values, unsupported = {}, []
    for name in SAMPLING_FIELDS:
        if not hasattr(params, name):
            unsupported.append(name)
            continue
        value = getattr(params, name)
        if dataclasses.is_dataclass(value):
            value = dataclasses.asdict(value)
        elif hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        try:
            values[name] = json.loads(json.dumps(value, allow_nan=False))
        except (TypeError, ValueError):
            unsupported.append(name)
    return {
        "schema_version": 1,
        "kind": "resolved_sampling_settings",
        "provenance": "observed_server_resolved",
        "parameters": values,
        "unsupported_fields": unsupported,
        "logprobs_mode": logprobs_mode,
        "handler_sha256": hashlib.sha256(Path(handler).read_bytes()).hexdigest(),
        "capture_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
