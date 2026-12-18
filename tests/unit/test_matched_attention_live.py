"""Actual CPU tensors and lifecycle faults; injected kernels stay simulated."""

import copy
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from prime_rl.utils import matched_attention_live as live
from prime_rl.utils.attention_observer import AttentionObserver
from prime_rl.utils.attention_replay import tensor_record
from prime_rl.utils.hidden_observer import HiddenObserver
from tests.unit.test_matched_attention_probe import call  # noqa: F401 -- shared CPU contract fixture


def test_dispatch_witness_restores_on_interrupt_and_checks_actual_calls():
    def kernel(value):
        return value + 1

    owner = SimpleNamespace(kernel=kernel)
    with pytest.raises(KeyboardInterrupt):
        with live.witness_call(owner, "kernel", kernel) as witness:
            assert owner.kernel(7) == 8
            raise KeyboardInterrupt()
    assert owner.kernel is kernel
    assert witness["calls"] == 1 and witness["restored"]
    with live.witness_call(owner, "kernel", kernel) as witness:
        pass
    assert witness["calls"] == 0 and witness["restored"]


def test_dispatch_witness_rejects_other_wrapper_without_overwriting_it():
    def original():
        pass

    def other():
        pass

    owner = SimpleNamespace(kernel=other)
    with pytest.raises(ValueError, match="Unexpected callable"):
        with live.witness_call(owner, "kernel", original):
            pytest.fail("Unexpected wrapper must not be replaced")
    owner.kernel = original
    with pytest.raises(ValueError, match="Cannot overwrite"):
        with live.witness_call(owner, "kernel", original):
            owner.kernel = other
    assert owner.kernel is other


def test_native_callback_binding_has_no_cpu_fallback():
    with pytest.raises(ValueError, match="requires a GPU"):
        live.native_callbacks(None, None, None, torch.ones(1), None)


@pytest.fixture
def wrapped(request):
    args, calls = request.getfixturevalue("call")
    observer = live.MatchedAttentionObserver.__new__(live.MatchedAttentionObserver)
    observer.arm, observer.reference, observer.context = (
        args["arm"],
        args["reference"],
        {
            **args["event"]["forward_context"],
            "case_id": "one",
            "repeat_id": args["repeat_id"],
            "cache_reset": args["cache_reset"],
        },
    )
    observer.hidden = SimpleNamespace(active={})
    observer.directory = args["directory"]
    observer.directory.mkdir()
    observer.probe_record = None
    args["event"]["original_physical_blocks"] = [0]

    def operands(*unused):
        return copy.deepcopy(args["event"]), {k: v.clone() for k, v in args["tensors"].items()}

    observer._sampler_operands = operands

    def callbacks(original, reference, tensors, output, native):
        return native, args["matched_call"], {"simulation": True}

    observer.callback_factory = callbacks

    def original(*unused, **kwargs):
        return args["native_call"]()

    metadata = SimpleNamespace(
        num_actual_tokens=3,
        **{k: args["tensors"][k] for k in ("query_start_loc", "seq_lens", "slot_mapping", "block_table")},
    )
    parameters = (None, *[args["tensors"][k] for k in ("query", "key", "value", "kv_cache")], metadata, args["output"])
    return args, calls, observer, original, parameters


@pytest.mark.parametrize("arm,expected", [("shadow", 2), ("matched", 1)])
def test_live_wrapper_retains_separate_consumed_bytes_and_no_native_label(wrapped, arm, expected):
    args, calls, observer, original, parameters = wrapped
    observer.arm = arm
    result = observer._sampler_forward(0, original)(*parameters)
    assert result is args["output"] and (result == expected).all()
    assert calls == ["native", "matched"]
    assert not list(observer.directory.glob("attention-*-layer-0.json"))
    dispatch = json.loads((observer.directory / "layer-zero-dispatch.json").read_text())
    assert not dispatch["callback_source_verified"] and not dispatch["gpu_execution"]
    values = load_file(observer.directory / "layer-zero-intervention" / "tensors.safetensors")
    assert (values["triton_native"] == 2).all() and (values["fa2_shadow"] == 1).all()
    assert (values["consumed"] == expected).all()
    with pytest.raises(ValueError, match="More than one"):
        observer._sampler_forward(0, original)(*parameters)


@pytest.mark.parametrize("mutated", ["query", "kv_cache", "block_table"])
def test_live_operand_mutation_is_detected_not_hidden_by_capture_snapshots(wrapped, mutated):
    args, _, observer, original, parameters = wrapped

    def native():
        args["tensors"][mutated].zero_()
        return args["output"].fill_(2)

    args["native_call"] = native
    if mutated == "block_table":
        args["tensors"][mutated].fill_(0)

        def native():
            args["tensors"][mutated].fill_(9)
            return args["output"].fill_(2)

        args["native_call"] = native
    with pytest.raises(ValueError):
        observer._sampler_forward(0, original)(*parameters)
    assert (args["output"] == 2).all()
    assert observer.probe_record is None


def test_dispatch_receipt_write_failure_aborts_and_restores_native(wrapped, monkeypatch):
    args, _, observer, original, parameters = wrapped
    write_json = live.write_json

    def fail_write(path, value):
        if path.name == "layer-zero-dispatch.json":
            raise OSError("receipt storage failed")
        write_json(path, value)

    monkeypatch.setattr(live, "write_json", fail_write)
    with pytest.raises(OSError):
        observer._sampler_forward(0, original)(*parameters)
    assert (args["output"] == 2).all() and observer.probe_record is None


def test_layer_one_routing_uses_ordinary_observer(wrapped, monkeypatch):
    _, _, observer, original, _ = wrapped
    calls = []
    monkeypatch.setattr(
        AttentionObserver, "_sampler_forward", lambda self, index, callback: calls.append((index, callback))
    )
    observer._sampler_forward(1, original)
    assert calls == [(1, original)]


def test_actual_decoder_layer_input_is_separate_and_hook_is_removed(tmp_path):
    class Decoder(torch.nn.Linear):
        def forward(self, hidden_states):
            return super().forward(hidden_states)

    layer = Decoder(4, 4, bias=False)
    model = SimpleNamespace(model=SimpleNamespace(layers=[torch.nn.Identity(), layer]))
    hidden = SimpleNamespace(directory=tmp_path, active_context={"request_id": "one"})
    observer = live.LayerOneInputObserver(model, hidden)
    inputs = torch.arange(12).reshape(1, 3, 4).float()
    layer(inputs)
    record, tensors = tensor_record(observer.record)
    assert record["boundary"] == "decoder_layer1_input" and torch.equal(tensors["layer1_input"], inputs)
    assert "forward_completed" not in record
    observer.close()
    layer(inputs + 1)
    assert not layer._forward_pre_hooks


@pytest.mark.parametrize("mode", ["train", "eval", "no_grad", "inference"])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_shared_observer_retains_real_execution_context_and_uncombined_boundaries(tmp_path, mode, checkpointing):
    class Decoder(torch.nn.Module):
        def forward(self, positions, hidden_states, residual):
            return hidden_states + residual

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed = torch.nn.Embedding(10, 4)
            self.model.layers = torch.nn.ModuleList([Decoder(), Decoder()])
            self.model.norm = torch.nn.RMSNorm(4)

        def forward(self, input_ids, position_ids):
            hidden = self.model.embed(input_ids)
            for layer in self.model.layers:
                hidden = layer(position_ids, hidden, torch.full_like(hidden, 3))
            return self.model.norm(hidden)

    model = Model()
    if checkpointing:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

        for index, layer in enumerate(model.model.layers):
            model.model.layers[index] = checkpoint_wrapper(layer, preserve_rng_state=False)
    if mode == "eval":
        model.eval()
    ids = torch.tensor([[1, 2, 3]])
    positions = torch.arange(3).unsqueeze(0)
    before = model(ids, positions)
    before.sum().backward()
    gradients = {name: value.grad.clone() for name, value in model.named_parameters()}
    model.zero_grad()
    observer = HiddenObserver(model, tmp_path / "observed", {})
    with torch.inference_mode(mode == "inference"), torch.set_grad_enabled(mode in ("train", "eval")):
        output = model(ids, position_ids=positions)
    assert torch.equal(before, output)
    if mode in ("train", "eval"):
        output.sum().backward()
        assert all(torch.equal(value.grad, gradients[name]) for name, value in model.named_parameters())
    record, tensors = tensor_record(tmp_path / "observed" / "forward-000001.json")
    context = record["execution_context"]
    assert context["model_training"] == (mode != "eval")
    assert context["grad_enabled"] == (mode in ("train", "eval"))
    assert context["inference_mode"] == (mode == "inference")
    assert context["decoder_layers_observed"] == [0, 1]
    assert bool(context["checkpoint_wrappers"]) == checkpointing
    assert torch.equal(tensors["decoder0_input"], model.model.embed(ids))
    assert torch.equal(tensors["decoder1_input"], tensors["decoder0_input"] + 3)
    assert (tensors["decoder0_residual"] == 3).all() and (tensors["decoder1_residual"] == 3).all()
    assert record["requires_grad"]["decoder0_input"] == (mode in ("train", "eval"))
    observer.close()
    assert all(not layer._forward_pre_hooks for layer in model.model.layers)


@pytest.mark.parametrize("install_failure", [False, True])
def test_observer_installation_restores_owned_wrappers_and_hooks(request, tmp_path, monkeypatch, install_failure):
    from prime_rl.utils import attention_observer

    args, _ = request.getfixturevalue("call")

    class TritonAttentionImpl:
        def forward(self, *args, **kwargs):
            return kwargs["output"]

    layers = []
    for _ in range(3):
        attention = torch.nn.Identity()
        attention.config = SimpleNamespace(_attn_implementation="vllm")
        layers.append(SimpleNamespace(self_attn=attention))
    model = SimpleNamespace(
        model=SimpleNamespace(layers=layers),
        text_config=SimpleNamespace(num_attention_heads=32, num_key_value_heads=8),
        attention_instances={
            i: SimpleNamespace(impl=TritonAttentionImpl(), num_heads=32, num_kv_heads=8) for i in range(3)
        },
    )
    hidden = SimpleNamespace(require_context=True, identity={"phase": "fixed"}, directory=tmp_path)
    original_functions = [model.attention_instances[i].impl.forward.__func__ for i in range(3)]
    monkeypatch.setattr(attention_observer, "runtime_pin", lambda: {"simulation": True})
    if install_failure:

        def refuse_hook(*unused, **kwargs):
            raise RuntimeError("hook installation failed")

        monkeypatch.setattr(layers[1].self_attn, "register_forward_pre_hook", refuse_hook)
        with pytest.raises(RuntimeError, match="hook installation"):
            live.MatchedAttentionObserver(model, hidden, arm="matched", reference=args["reference"], context={})
    else:
        observer = live.MatchedAttentionObserver(model, hidden, arm="matched", reference=args["reference"], context={})
        assert model.attention_instances[2].impl.forward.__func__ is original_functions[2]
        observer.close()
    assert all(model.attention_instances[i].impl.forward.__func__ is original_functions[i] for i in range(3))
    assert all(not layer.self_attn._forward_pre_hooks for layer in layers)


@pytest.mark.parametrize(
    "change",
    [
        None,
        "plan",
        "checkpoint",
        "load_nonce",
        "loaded_generation",
        "case_id",
        "request_id",
        "repeat_id",
        "forward_start_receipt",
        "forward_start_sequence",
        "cache_reset",
    ],
)
def test_request_joins_require_current_load_and_complete_identity(change):
    loaded = {
        "plan": "plan",
        "phase": "fixed",
        "checkpoint": "weights",
        "policy_version": 0,
        "load_nonce": "nonce",
        "generation": 1,
    }
    context = {
        **loaded,
        "loaded_generation": 1,
        "session": "session",
        "case_id": "one",
        "request_id": "request",
        "repeat_id": "repeat",
        "forward_start_receipt": "receipt",
        "forward_start_sequence": 1,
        "cache_reset": {"repeat_id": "repeat", "acknowledged": True},
    }
    plan = {"phases": {"fixed": {"probes": [{"case_id": "one", "prompt_token_ids": [1, 2]}]}}}
    if change is None:
        assert live.validate_request_context(context, loaded, plan)["prompt_token_ids"] == [1, 2]
        return
    context[change] = "../unsafe" if change == "repeat_id" else None
    with pytest.raises(ValueError):
        live.validate_request_context(context, loaded, plan)


@pytest.mark.parametrize(
    "change",
    [
        None,
        "logprobs_mode",
        "chunking",
        "backend",
        "backend_per_kind",
        "model_impl",
        "head",
        "hf_ops",
        "extra",
        "length",
        "seed",
        "generation",
        "override",
        "unknown_authored",
    ],
)
def test_diagnostic_checks_actual_sampler_controls_beyond_model_metadata(change):
    additional = {"fp32_lm_head": True, "fp32_router_logits": True, "preserve_hf_qwen3_ops": True}
    authored = {
        "enable_fp32_lm_head": True,
        "enable_fp32_router_logits": True,
        "enable_hf_qwen3_rms_norm": False,
        "preserve_hf_qwen3_ops": True,
        "model": {"max_model_len": 2048},
        "seed": 0,
        "vllm_extra": {
            "logprobs_mode": "raw_logprobs",
            "enable_chunked_prefill": True,
            "attention_backend": "TRITON_ATTN",
            "model_impl": "transformers",
            "generation_config": "vllm",
            "override_generation_config": {"eos_token_id": [4]},
        },
    }
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            logprobs_mode="raw_logprobs",
            model_impl="transformers",
            generation_config="vllm",
            override_generation_config={"eos_token_id": [4]},
            max_model_len=2048,
            seed=0,
        ),
        attention_config=SimpleNamespace(backend=SimpleNamespace(name="TRITON_ATTN"), backend_per_kind={}),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=True),
        additional_config=additional,
    )
    if change is None:
        assert live.validate_sampler_settings(config, authored)["chunked_prefill"] is True
        return
    if change == "logprobs_mode":
        config.model_config.logprobs_mode = "processed_logprobs"
    elif change == "chunking":
        config.scheduler_config.enable_chunked_prefill = False
    elif change == "backend":
        config.attention_config.backend.name = "FLASH_ATTN"
    elif change == "backend_per_kind":
        config.attention_config.backend_per_kind["decoder"] = "TRITON_ATTN"
    elif change == "model_impl":
        config.model_config.model_impl = "auto"
    elif change in ("head", "hf_ops"):
        additional["fp32_lm_head" if change == "head" else "preserve_hf_qwen3_ops"] = False
    elif change == "extra":
        additional["unknown_numeric"] = True
    elif change == "length":
        config.model_config.max_model_len = 4096
    elif change == "seed":
        config.model_config.seed = 1
    elif change == "generation":
        config.model_config.generation_config = "auto"
    elif change == "override":
        config.model_config.override_generation_config = {"eos_token_id": [3]}
    elif change == "unknown_authored":
        authored["vllm_extra"]["unknown_numeric"] = True
    with pytest.raises(ValueError):
        live.validate_sampler_settings(config, authored)
