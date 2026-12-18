"""Explicit native layer-zero intervention and scoped dispatch witnesses."""

import hashlib
import inspect
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

from safetensors.torch import save

from prime_rl.utils.attention_observer import (
    AttentionObserver,
    compact_blocks,
    layout,
    require,
    same_bytes,
    source_pin,
    trainer_dispatch,
)
from prime_rl.utils.hidden_observer import _snapshot, decoder_inputs
from prime_rl.utils.matched_attention_probe import prepare_fa2_arguments, run_layer_zero_probe
from prime_rl.utils.parity_capture import file_digest
from prime_rl.utils.parity_smoke import write_json


@contextmanager
def witness_call(owner, name, expected):
    """Observe actual calls while refusing to replace an unexpected wrapper."""
    require(getattr(owner, name) is expected, "Unexpected callable before dispatch observation: " + name)
    evidence = {"function": source_pin(expected), "calls": 0, "restored": False}

    @wraps(expected)
    def observed(*args, **kwargs):
        evidence["calls"] += 1
        return expected(*args, **kwargs)

    setattr(owner, name, observed)
    try:
        yield evidence
    finally:
        require(getattr(owner, name) is observed, "Cannot overwrite another dispatch wrapper: " + name)
        setattr(owner, name, expected)
        evidence["restored"] = True


def native_callbacks(original, reference, tensors, output, call_native):
    """Bind exact installed native entrypoints; no CPU/fake fallback."""
    require(output.device.type == "cuda", "Native callback qualification requires a GPU")
    import transformers.modeling_flash_attention_utils as hf_utils
    import vllm.v1.attention.backends.triton_attn as triton_backend
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from transformers.integrations.flash_attention import flash_attention_forward
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    trainer = reference[0]
    require(
        getattr(original, "__func__", None) is triton_backend.TritonAttentionImpl.forward,
        "Sampler callback is not the original TritonAttentionImpl method",
    )
    require(inspect.unwrap(original.__func__) is original.__func__, "Unexpected decorated Triton method")
    require(
        inspect.unwrap(flash_attention_forward) is flash_attention_forward, "Unexpected decorated HF FA2 entrypoint"
    )
    require(
        source_pin(original)["source_sha256"]
        == trainer["runtime"]["sources"]["vllm/v1/attention/backends/triton_attn.py"]
        and source_pin(unified_attention)["source_sha256"]
        == trainer["runtime"]["sources"]["vllm/v1/attention/ops/triton_unified_attention.py"],
        "Triton callable source differs from fresh reference runtime",
    )
    require(source_pin(flash_attention_forward) == trainer["native_attention"], "Trainer FA2 entrypoint changed")
    (dense, varlen, _, _, _), _ = hf_utils.lazy_import_flash_attention("flash_attention_2")
    require(dense is flash_attn_func and varlen is flash_attn_varlen_func, "FA2 lazy import has an unexpected wrapper")
    require(triton_backend.unified_attention is unified_attention, "Triton dispatch has an unexpected wrapper")
    evidence = {
        "native_entrypoint": source_pin(original),
        "matched_entrypoint": source_pin(flash_attention_forward),
        "native_dispatch": None,
        "matched_dispatch": None,
    }

    def native():
        with witness_call(triton_backend, "unified_attention", unified_attention) as observed:
            result = call_native()
        require(observed["calls"] == 1, "Native call did not dispatch exactly once to unified attention")
        evidence["native_dispatch"] = observed
        return result

    def matched():
        query, key, value, kwargs = prepare_fa2_arguments(reference, tensors, output.device)
        dispatch = trainer_dispatch(query, None, kwargs)
        require(dispatch == trainer["fa_dispatch"], "FA2 dispatch differs from fresh trainer")
        require(dispatch["mode"] in ("dense", "varlen"), "Unsupported matched FA2 dispatch")
        module = SimpleNamespace(
            is_causal=True, layer_idx=0, config=SimpleNamespace(_attn_implementation="flash_attention_2")
        )
        with witness_call(hf_utils, "_flash_fn", dense) as dense_calls:
            with witness_call(hf_utils, "_flash_varlen_fn", varlen) as varlen_calls:
                result = flash_attention_forward(module, query, key, value, None, **kwargs)[0]
        expected = (1, 0) if dispatch["mode"] == "dense" else (0, 1)
        require((dense_calls["calls"], varlen_calls["calls"]) == expected, "Observed FA2 dispatch differs")
        evidence["matched_dispatch"] = {"mode": dispatch["mode"], "dense": dense_calls, "varlen": varlen_calls}
        return result[0]

    return native, matched, evidence


class MatchedAttentionObserver(AttentionObserver):
    """Capture layer one normally and give layer zero its own honest schema."""

    def __init__(self, model, hidden, *, arm, reference, context, callback_factory=native_callbacks):
        require(arm in ("shadow", "matched"), "Only intervention arms install this observer")
        require(
            callback_factory is native_callbacks or reference[0]["evidence"]["simulation"],
            "Fake callbacks require simulation",
        )
        self.arm, self.reference, self.context = arm, reference, context
        self.callback_factory = callback_factory
        self.probe_record = None
        super().__init__(model, hidden, [0, 1], sampler=True)

    def _sampler_forward(self, index, original):
        if index != 0:
            return super()._sampler_forward(index, original)

        @wraps(original)
        def forward(layer, query, key, value, kv_cache, attn_metadata, output, **kwargs):
            require(
                self.hidden.active is not None and attn_metadata is not None,
                "Intervention requires a bound full request",
            )
            require(self.probe_record is None, "More than one layer-zero call in a fixed request")
            event, tensors = self._sampler_operands(
                index, original, layer, query, key, value, kv_cache, attn_metadata, output, kwargs
            )
            event["verified_case_id"] = self.context["case_id"]
            call_record = self.directory / "layer-zero-call.json"
            write_json(
                call_record,
                {
                    "kind": "prime_rl_matched_attention_call",
                    "arm": self.arm,
                    "simulation": self.reference[0]["evidence"]["simulation"],
                    "forward_context": self.context,
                    "native_operand_event": event,
                    "scope": "Pre-call operands and original layouts; completion and consumed bytes are recorded separately",
                },
            )
            size = attn_metadata.num_actual_tokens
            # Keep live inputs in the core's before/after checks, including a
            # refreshed compact copy of the physical cache after each callback.
            for name, value_ in (("query", query), ("key", key), ("value", value)):
                tensors[name] = value_[:size]
            for name in ("query_start_loc", "seq_lens", "slot_mapping", "block_table"):
                tensors[name] = getattr(attn_metadata, name)
            native_snapshot = None
            original_layout, pointer = layout(output), output.data_ptr()

            def refresh_cache():
                cache, table, physical = compact_blocks(kv_cache, attn_metadata.block_table, attn_metadata.seq_lens)
                require(physical == event["original_physical_blocks"], "Cache block mapping changed during attention")
                tensors.update(kv_cache=cache, compact_block_table=table)

            def call_native():
                nonlocal native_snapshot
                result = original(layer, query, key, value, kv_cache, attn_metadata, output=output, **kwargs)
                native_snapshot = _snapshot(output)
                refresh_cache()
                return result

            native, matched, dispatch = self.callback_factory(original, self.reference, tensors, output, call_native)

            def call_matched():
                result = matched()
                refresh_cache()
                return result

            try:
                result, _ = run_layer_zero_probe(
                    arm=self.arm,
                    reference=self.reference,
                    event=event,
                    tensors=tensors,
                    output=output,
                    native_call=native,
                    matched_call=call_matched,
                    directory=self.directory / "layer-zero-intervention",
                    repeat_id=self.context["repeat_id"],
                    cache_reset=self.context["cache_reset"],
                )
                receipt = {
                    "kind": "prime_rl_matched_attention_dispatch",
                    "forward_context": self.context,
                    "arm": self.arm,
                    "callback_source_verified": self.callback_factory is native_callbacks,
                    "simulation": self.reference[0]["evidence"]["simulation"],
                    "gpu_execution": output.device.type == "cuda",
                    "dispatch": dispatch,
                    "call_record": str(call_record),
                    "call_record_sha256": file_digest(call_record),
                    "core_record_sha256": file_digest(self.directory / "layer-zero-intervention" / "record.json"),
                }
                path = self.directory / "layer-zero-dispatch.json"
                write_json(path, receipt)
                self.probe_record = self.directory / "layer-zero-intervention" / "record.json"
                return result
            except BaseException:
                if native_snapshot is not None and layout(output) == original_layout and output.data_ptr() == pointer:
                    output.copy_(native_snapshot.to(output.device))
                    require(same_bytes(_snapshot(output), native_snapshot), "Native output restoration failed")
                raise

        return forward


class LayerOneInputObserver:
    """Actual decoder-layer input, distinct from its post-norm projection input."""

    def __init__(self, model, hidden):
        self.hidden, self.record = hidden, None
        self.handle = model.model.layers[1].register_forward_pre_hook(self._before, with_kwargs=True)

    def _before(self, module, args, kwargs):
        require(self.record is None and self.hidden.active_context is not None, "Unexpected layer-one boundary call")
        value, residual = decoder_inputs(module, args, kwargs)
        require(residual is None, "Prelude layer-one boundary must not silently omit a residual")
        tensors = {"layer1_input": _snapshot(value)}
        raw = save(tensors)
        target = self.hidden.directory / "layer-one-input.safetensors"
        with target.open("xb") as stream:
            stream.write(raw)
        self.record = self.hidden.directory / "layer-one-input.json"
        write_json(
            self.record,
            {
                "kind": "prime_rl_decoder_layer_input",
                "layer": 1,
                "boundary": "decoder_layer1_input",
                "forward_context": self.hidden.active_context,
                "tensor_file": target.name,
                "tensor_sha256": hashlib.sha256(raw).hexdigest(),
                "layout": layout(value),
                "tensors": {"layer1_input": {"shape": list(tensors["layer1_input"].shape), "dtype": str(value.dtype)}},
                "completion_scope": "Before input norm. Boundary only; join completed hidden forward and journal",
            },
        )

    def close(self):
        self.handle.remove()


def validate_request_context(context, loaded, plan):
    for key in ("plan", "phase", "checkpoint", "policy_version", "load_nonce"):
        require(context.get(key) == loaded[key], "Request differs from loaded state: " + key)
    require(context.get("loaded_generation") == loaded["generation"], "Request names a stale load generation")
    for key in ("session", "case_id", "repeat_id", "request_id", "forward_start_receipt"):
        require(isinstance(context.get(key), str) and context[key], "Missing request identity: " + key)
    require(
        type(context.get("forward_start_sequence")) is int and context["forward_start_sequence"] > 0,
        "Missing forward sequence",
    )
    repeat = context["repeat_id"]
    require(Path(repeat).name == repeat and repeat not in (".", ".."), "Unsafe repeat identity")
    require(context.get("cache_reset") == {"repeat_id": repeat, "acknowledged": True}, "Missing request cache reset")
    probes = [row for row in plan["phases"]["fixed"]["probes"] if row["case_id"] == context["case_id"]]
    require(len(probes) == 1, "Request is not a unique planned probe")
    return probes[0]


def validate_sampler_settings(config, authored):
    """Additional fixed-diagnostic checks; ordinary runtime rules stay unchanged."""
    extra = authored["vllm_extra"]
    require(
        set(extra)
        <= {
            "attention_backend",
            "enable_chunked_prefill",
            "model_impl",
            "logprobs_mode",
            "generation_config",
            "override_generation_config",
            "tokenizer",
            "additional_config",
        },
        "Unknown authored diagnostic sampler options",
    )
    additional = dict(extra.get("additional_config", {}))
    for authored_name, native_name in (
        ("enable_fp32_lm_head", "fp32_lm_head"),
        ("enable_fp32_router_logits", "fp32_router_logits"),
        ("enable_hf_qwen3_rms_norm", "hf_qwen3_rms_norm"),
        ("preserve_hf_qwen3_ops", "preserve_hf_qwen3_ops"),
    ):
        if authored[authored_name]:
            additional[native_name] = True
    require(
        set(additional) <= {"fp32_lm_head", "fp32_router_logits", "hf_qwen3_rms_norm", "preserve_hf_qwen3_ops"},
        "Unknown additional sampler controls",
    )
    expected = {
        "logprobs_mode": extra["logprobs_mode"],
        "chunked_prefill": extra["enable_chunked_prefill"],
        "attention_backend": extra["attention_backend"],
        "model_impl": extra["model_impl"],
        "generation_config": extra["generation_config"],
        "override_generation_config": extra["override_generation_config"],
        "additional_config": additional,
        "max_model_len": authored["model"]["max_model_len"],
        "seed": authored["seed"],
    }
    backend = config.attention_config.backend
    actual = {
        "logprobs_mode": config.model_config.logprobs_mode,
        "chunked_prefill": config.scheduler_config.enable_chunked_prefill,
        "attention_backend": getattr(backend, "name", backend),
        "model_impl": config.model_config.model_impl,
        "generation_config": config.model_config.generation_config,
        "override_generation_config": config.model_config.override_generation_config,
        "additional_config": config.additional_config or {},
        "max_model_len": config.model_config.max_model_len,
        "seed": config.model_config.seed,
    }
    require(not config.attention_config.backend_per_kind, "Per-kind attention backend overrides are unsupported")
    require(actual == expected, "Actual sampler controls differ from the retained authored configuration")
    require(
        actual["logprobs_mode"] == "raw_logprobs"
        and actual["model_impl"] == "transformers"
        and actual["attention_backend"] == "TRITON_ATTN"
        and additional.get("fp32_lm_head") is True
        and additional.get("preserve_hf_qwen3_ops") is True
        and not additional.get("hf_qwen3_rms_norm"),
        "Diagnostic requires raw logprobs, preserved HF operations and FP32 output head",
    )
    return actual
