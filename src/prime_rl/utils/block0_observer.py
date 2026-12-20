"""Selected native block-zero rows; observation never substitutes model values."""

import hashlib
import inspect
from functools import wraps
from pathlib import Path

import torch

from prime_rl.utils.hidden_observer import _layout, _snapshot


def require(condition, message):
    if not condition:
        raise ValueError(message)


def function_pin(function):
    function = inspect.unwrap(function)
    path = Path(inspect.getsourcefile(function))
    return {
        "module": function.__module__,
        "qualname": function.__qualname__,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


class Block0Observer:
    def __init__(self, model, hidden, positions, *, sampler):
        require(
            positions
            and all(type(position) is int and position >= 0 for position in positions)
            and len(set(positions)) == len(positions),
            "Block-zero positions must be distinct nonnegative integers",
        )
        self.hidden, self.positions = hidden, tuple(positions)
        self.sampler = sampler
        self.handles, self.restore = [], None
        self.required, self.sources = set(), {}
        layer = model.model.layers[0]
        while hasattr(layer, "_checkpoint_wrapped_module"):
            layer = layer._checkpoint_wrapped_module
        attention = layer.self_attn
        require(
            attention.config._attn_implementation == ("vllm" if sampler else "flash_attention_2"),
            "Block-zero observation requires native HF FA2 or preserved-HF vLLM attention",
        )
        targets = {
            "input_norm": layer.input_layernorm,
            "q_projection": attention.q_proj,
            "k_projection": attention.k_proj,
            "v_projection": attention.v_proj,
            "q_norm": attention.q_norm,
            "k_norm": attention.k_norm,
            "output_projection": attention.o_proj,
            "post_attention_norm": layer.post_attention_layernorm,
            "mlp_gate": layer.mlp.gate_proj,
            "mlp_up": layer.mlp.up_proj,
            "mlp_activation": layer.mlp.act_fn,
            "mlp_down": layer.mlp.down_proj,
            "block": layer,
        }
        self.identity = {
            "observer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "requested_positions": list(self.positions),
            "attention_boundary": "sampler paged-attention entry" if sampler else "trainer HF FA2 dispatch input",
            "semantics": "Actual selected tensor rows; other dimensions flattened only in CPU evidence. No normalization, residual addition or attention is recomputed. Attention entry operands are not asserted to be final compiled-kernel arguments.",
        }
        try:
            for name, module in targets.items():
                self.sources[name] = {
                    "class": type(module).__module__ + "." + type(module).__qualname__,
                    "forward": function_pin(module.forward),
                }
                if name in ("output_projection", "post_attention_norm", "mlp_down"):
                    key = name + "_input"
                    self.required.add(key)
                    self.handles.append(module.register_forward_pre_hook(self._before(key), with_kwargs=True))
                key = name + "_output"
                self.required.add(key)
                self.handles.append(module.register_forward_hook(self._after(key), with_kwargs=True))
            self.required.update("attention_" + name for name in ("query", "key", "value"))
            if sampler:
                paged = model.attention_instances[0]
                require(
                    "forward" not in paged.__dict__,
                    "Block-zero observation refuses an existing paged attention wrapper",
                )
                original = paged.forward
                self.sources["attention_entry"] = function_pin(original)

                @wraps(original)
                def observed(query, key, value, *args, **kwargs):
                    for name, tensor in (("query", query), ("key", key), ("value", value)):
                        self.capture("attention_" + name, tensor, token_axis=0)
                    return original(query, key, value, *args, **kwargs)

                paged.forward = observed
                self.restore = paged, original, observed
            else:
                from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

                original = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]
                self.sources["attention_entry"] = function_pin(original)

                @wraps(original)
                def observed(module, query, key, value, *args, **kwargs):
                    if module is attention:
                        for name, tensor in (("query", query), ("key", key), ("value", value)):
                            self.capture("attention_" + name, tensor, token_axis=2)
                    return original(module, query, key, value, *args, **kwargs)

                ALL_ATTENTION_FUNCTIONS["flash_attention_2"] = observed
                self.restore = ALL_ATTENTION_FUNCTIONS, original, observed
        except BaseException:
            self.close()
            raise

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        if self.restore is not None:
            owner, original, observed = self.restore
            if self.sampler:
                require(owner.forward is observed, "Cannot restore a replaced block-zero paged observer")
                del owner.forward
            else:
                require(
                    owner["flash_attention_2"] is observed, "Cannot restore a replaced block-zero attention observer"
                )
                owner["flash_attention_2"] = original
            self.restore = None

    def _before(self, name):
        def capture(module, args, kwargs):
            value = kwargs.get("input", kwargs.get("x", kwargs.get("hidden_states", args[0] if args else None)))
            self.capture(name, value)

        return capture

    def _after(self, name):
        def capture(module, args, kwargs, output):
            self.capture(name, output[0] if isinstance(output, tuple) else output)

        return capture

    def capture(self, name, value, *, token_axis=None):
        hidden = self.hidden
        if hidden.active is None:
            return
        require(hidden.active_context is not None, "Block-zero rows require a bound native forward context")
        require(isinstance(value, torch.Tensor), "Block-zero boundary must return an actual tensor")
        ids, positions = hidden.active["input_ids"], hidden.active["positions"]
        require(
            ids.ndim == 1 or (ids.ndim == 2 and ids.shape[0] == 1), "Block-zero capture requires one token sequence"
        )
        if token_axis is None:
            token_axis = 0 if value.ndim == 2 else 1
        require(
            value.ndim > token_axis and value.shape[token_axis] == ids.numel(),
            "Block-zero boundary token rows differ from observed IDs",
        )
        if token_axis != 0:
            require(value.shape[0] == 1, "Block-zero capture requires a singleton batch")
        logical_positions = positions.flatten().tolist()
        require(
            len(set(logical_positions)) == len(logical_positions),
            "Block-zero token positions must be unambiguous within one sequence",
        )
        selected = [index for index, position in enumerate(logical_positions) if position in self.positions]
        key = "block0_" + name
        require(key not in hidden.active, "Block-zero boundary repeated within one observed forward")
        rows = value.detach().index_select(token_axis, torch.tensor(selected, device=value.device, dtype=torch.long))
        rows = rows.movedim(token_axis, 0).reshape(len(selected), value.numel() // ids.numel())
        hidden.active[key] = _snapshot(rows)
        hidden.source_layout[key] = _layout(value)
        hidden.requires_grad[key] = value.requires_grad
        record = hidden.execution_context.setdefault(
            "block0", {**self.identity, "sources": self.sources, "order": [], "rows": {}}
        )
        record["order"].append(name)
        record["rows"][name] = {
            "token_axis": token_axis,
            "row_indices": selected,
            "positions": positions.flatten()[selected].tolist(),
            "input_ids": ids.flatten()[selected].tolist(),
            "source_layout": _layout(value),
        }

    def missing(self, tensors):
        return sorted(name for name in self.required if "block0_" + name not in tensors)
