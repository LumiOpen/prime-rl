"""Opt-in final-norm tensors for parity diagnosis; hooks never replace model values."""

import hashlib
import inspect
import json
from pathlib import Path

import torch
from safetensors.torch import save


def _snapshot(value):
    if not isinstance(value, torch.Tensor):
        raise ValueError("Hidden observer requires tensor inputs and explicit token positions")
    return value.detach().to("cpu").clone().contiguous()


def _layout(value):
    if not isinstance(value, torch.Tensor):
        raise ValueError("Hidden observer requires tensor inputs and explicit token positions")
    return {
        "shape": list(value.shape),
        "stride": list(value.stride()),
        "is_contiguous": value.is_contiguous(),
        "dtype": str(value.dtype),
        "device": str(value.device),
    }


def decoder_inputs(module, args, kwargs):
    target = module
    while hasattr(target, "_checkpoint_wrapped_module"):
        target = target._checkpoint_wrapped_module
    bound = inspect.signature(target.forward).bind_partial(*args, **kwargs).arguments
    hidden = bound.get("hidden_states", bound.get("x"))
    if not isinstance(hidden, torch.Tensor):
        raise ValueError("Decoder boundary requires explicitly named hidden_states or x")
    return hidden, bound.get("residual")


class HiddenObserver:
    def __init__(self, model, directory, identity, *, sampler=False, require_context=False, block0_positions=()):
        norm = getattr(getattr(model, "model", None), "norm", None)
        if not isinstance(norm, torch.nn.Module):
            raise ValueError("Hidden observer requires model.model.norm")
        self.directory = Path(directory)
        identity = {
            **identity,
            "model_class": type(model).__module__ + "." + type(model).__qualname__,
            "norm_class": type(norm).__module__ + "." + type(norm).__qualname__,
            "norm_epsilon": getattr(norm, "variance_epsilon", getattr(norm, "eps", None)),
            "observer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        self.identity = json.loads(json.dumps(identity, allow_nan=False))
        self.directory.mkdir(parents=True, exist_ok=False)
        with (self.directory / "observer.json").open("x") as stream:
            json.dump(
                {
                    "schema_version": 1,
                    "identity": self.identity,
                    "attached": True,
                    "sampler": sampler,
                    "require_context": require_context,
                },
                stream,
                indent=2,
            )
            stream.write("\n")
        self.sampler = sampler
        self.require_context = require_context
        self.context = None
        self.active_context = None
        self.active = None
        self.source_layout = None
        self.execution_context = None
        self.requires_grad = None
        self.sequence = 0
        layers = getattr(model.model, "layers", ())
        self.decoder_layers = {id(layers[i]): i for i in range(min(2, len(layers)))}
        self.handles = []
        try:
            self.handles.append(model.register_forward_pre_hook(self._begin, with_kwargs=True))
            self.handles.append(norm.register_forward_pre_hook(self._before_norm, with_kwargs=True))
            self.handles.append(norm.register_forward_hook(self._after_norm, with_kwargs=True))
            self.handles.append(model.register_forward_hook(self._finish, with_kwargs=True, always_call=True))
            for index in self.decoder_layers.values():
                self.handles.append(layers[index].register_forward_pre_hook(self._before_decoder, with_kwargs=True))
            if block0_positions:
                from prime_rl.utils.block0_observer import Block0Observer

                self.block0_observer = Block0Observer(model, self, block0_positions, sampler=sampler)
        except BaseException:
            self.close()
            raise

    def close(self):
        block0 = getattr(self, "block0_observer", None)
        if block0 is not None:
            block0.close()
            self.block0_observer = None
        attention = getattr(self, "attention_observer", None)
        if attention is not None:
            attention.close()
            self.attention_observer = None
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def set_context(self, context):
        if self.active is not None or self.context is not None:
            raise ValueError("Hidden observer context requires an idle, unbound model")
        if not isinstance(context, dict) or not isinstance(context.get("forward_start_receipt"), str):
            raise ValueError("Hidden observer context requires a journal forward-start receipt")
        self.context = json.loads(json.dumps(context, allow_nan=False))

    def clear_context(self, receipt):
        if self.active is not None:
            raise ValueError("Cannot clear hidden observer context during a model forward")
        if self.context is not None and self.context["forward_start_receipt"] != receipt:
            raise ValueError("Cannot clear a different hidden observer request")
        self.context = None

    def _begin(self, module, args, kwargs):
        if self.active is not None:
            raise ValueError("Hidden observer requires serial, non-nested model forwards")
        if self.require_context and self.context is None:
            raise ValueError("Hidden observer requires a bound journal forward context")
        ids = kwargs.get("input_ids", args[0] if args else None)
        positions = kwargs.get("position_ids", kwargs.get("positions"))
        if positions is None and self.sampler and len(args) > 1:
            positions = args[1]
        source_layout = {"input_ids": _layout(ids), "positions": _layout(positions)}
        ids, positions = _snapshot(ids), _snapshot(positions)
        if positions.shape != ids.shape:
            if ids.ndim != 2 or positions.ndim != 2 or positions.shape != (1, ids.shape[1]):
                raise ValueError("Positions must match token IDs; only a shared complete batch row may broadcast")
            positions = positions.expand_as(ids).clone().contiguous()
        self.active = {"input_ids": ids, "positions": positions}
        self.source_layout = source_layout
        self.requires_grad = {"input_ids": False, "positions": False}
        checkpointing = getattr(module, "is_activation_checkpointing", None)
        if checkpointing is None:
            checkpointing = getattr(module, "is_gradient_checkpointing", None)
        self.execution_context = {
            "model_training": module.training,
            "grad_enabled": torch.is_grad_enabled(),
            "inference_mode": torch.is_inference_mode_enabled(),
            "hf_gradient_checkpointing": checkpointing,
            "checkpoint_wrappers": {
                name: {
                    "class": type(child).__module__ + "." + type(child).__qualname__,
                    "implementation": str(getattr(child, "checkpoint_impl", "unknown")),
                }
                for name, child in module.named_modules()
                if hasattr(child, "_checkpoint_wrapped_module")
            },
            "decoder_layers_observed": list(self.decoder_layers.values()),
        }
        self.active_context = json.loads(json.dumps(self.context, allow_nan=False))

    def _capture(self, name, value):
        self.source_layout[name] = _layout(value)
        self.requires_grad[name] = value.requires_grad
        self.active[name] = _snapshot(value)

    def _before_decoder(self, module, args, kwargs):
        if self.active is None:
            return  # Checkpoint recomputation is outside the original observed forward.
        index = self.decoder_layers[id(module)]
        name = f"decoder{index}_input"
        if name in self.active:
            raise ValueError("Decoder boundary was called twice in one observed forward")
        hidden, residual = decoder_inputs(module, args, kwargs)
        self._capture(name, hidden)
        if residual is not None:
            self._capture(f"decoder{index}_residual", residual)

    def _before_norm(self, module, args, kwargs):
        if self.active is None or "norm_input" in self.active:
            raise ValueError("Hidden observer requires one final norm per model forward")
        hidden = kwargs.get("x", kwargs.get("hidden_states", args[0] if args else None))
        residual = kwargs.get("residual", args[1] if len(args) > 1 else None)
        self._capture("norm_input", hidden)
        if residual is not None:
            self._capture("norm_residual", residual)

    def _after_norm(self, module, args, kwargs, output):
        if self.active is None:
            raise ValueError("Final norm output has no observed model forward")
        normalized = output[0] if isinstance(output, tuple) else output
        self._capture("norm_output", normalized)
        if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
            self._capture("norm_output_residual", output[1])

    def _finish(self, module, args, kwargs, output):
        tensors, self.active = self.active, None
        context, self.active_context = self.active_context, None
        source_layout, self.source_layout = self.source_layout, None
        execution_context, self.execution_context = self.execution_context, None
        requires_grad, self.requires_grad = self.requires_grad, None
        if tensors is None:
            return
        self.sequence += 1
        complete = output is not None and "norm_input" in tensors and "norm_output" in tensors
        error = None
        row_layout = "unchanged"
        if complete:
            ids_shape = tensors["input_ids"].shape
            names = [
                name
                for name in ("norm_input", "norm_output", "norm_residual", "norm_output_residual")
                if name in tensors
            ]
            if (
                self.sampler
                and len(ids_shape) == 1
                and all(tensors[name].shape[:-1] == (1, *ids_shape) for name in names)
            ):
                # The Transformers backend wraps a flat token stream in one
                # batch dimension. Preserve norm snapshots and every token row.
                tensors["input_ids"] = tensors["input_ids"].unsqueeze(0)
                tensors["positions"] = tensors["positions"].unsqueeze(0)
                ids_shape = tensors["input_ids"].shape
                row_layout = "outer_flat_tokens_inner_singleton_batch"
            for name in ["norm_input", "norm_output", "norm_residual", "norm_output_residual"]:
                if name in tensors and tensors[name].shape[:-1] != ids_shape:
                    error = "Final norm rows do not align exactly with observed token IDs and positions"
                    complete = False
        elif output is not None:
            error = "Successful model forward did not produce a complete final norm observation"
        block0 = getattr(self, "block0_observer", None)
        if output is not None and block0 is not None and block0.missing(tensors):
            error = "Successful model forward omitted block-zero boundaries: " + repr(block0.missing(tensors))
            complete = False
        payload = save(tensors)
        name = f"forward-{self.sequence:06d}"
        with (self.directory / f"{name}.safetensors").open("xb") as stream:
            stream.write(payload)
        record = {
            "schema_version": 1,
            "kind": "prime_rl_final_norm_observation",
            "identity": self.identity,
            "forward_context": context,
            "sampler": self.sampler,
            "sequence": self.sequence,
            "forward_completed": complete,
            "model_output_returned": output is not None,
            "capture_error": error,
            "tensor_file": f"{name}.safetensors",
            "tensor_sha256": hashlib.sha256(payload).hexdigest(),
            "tensors": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in tensors.items()},
            "source_layout": source_layout,
            "requires_grad": requires_grad,
            "execution_context": execution_context,
            "row_layout": row_layout,
            "layout_scope": "Original tensor layout before snapshot, position-row broadcast or copied ID/position singleton-batch promotion; serialized tensors are contiguous CPU copies. Layout alone does not identify the executed kernel.",
            "semantics": "Input-token row positions, before next-token shift. Delta, residual, returned residual and normalized output remain separate. A fused norm may normalize a higher-precision sum than its returned residual; no sum or norm is recomputed.",
            "decoder_boundary_semantics": "decoderN_input is the raw hidden_states/x at decoder-layer entry before its input norm; decoderN_residual is retained separately when explicitly supplied. No addition or normalization is recomputed.",
            "scope": "Diagnostic only; match observed token IDs/positions to a unique retained probe before comparing vectors.",
            "completion_scope": "Model returned and observed rows align; does not certify subsequent hooks, backward, optimizer or step completion.",
        }
        with (self.directory / f"{name}.json").open("x") as stream:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write("\n")
        if error is not None:
            raise ValueError(error)
