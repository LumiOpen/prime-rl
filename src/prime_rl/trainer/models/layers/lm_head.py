from __future__ import annotations

import os
import types
from typing import TypedDict

import torch
import torch.nn as nn
from torch import Tensor

from prime_rl.utils.logger import get_logger
from prime_rl.utils.vlm import get_final_logit_softcapping


class PrimeLmOutput(TypedDict, total=False):
    """Output from LM head - a TypedDict so pytree can find tensors for FSDP2 hooks."""

    logits: Tensor | None
    logprobs: Tensor | None
    entropy: Tensor | None
    loss: Tensor | None


def cast_float_and_contiguous(output: PrimeLmOutput) -> PrimeLmOutput:
    """Convert tensors in PrimeLmOutput to float and make contiguous."""

    def _float_and_contiguous(tensor: Tensor | None) -> Tensor | None:
        return tensor.float().contiguous() if tensor is not None else None

    return PrimeLmOutput(
        logits=_float_and_contiguous(output.get("logits")),
        logprobs=_float_and_contiguous(output.get("logprobs")),
        entropy=_float_and_contiguous(output.get("entropy")),
        loss=output.get("loss"),
    )


class FusedOutputLinear(torch.nn.Linear):
    def __init__(self, in_features: int, out_features: int, chunk_size: int, *, fp32_output: bool = False):
        super().__init__(in_features, out_features, bias=False)
        self.chunk_size = chunk_size
        self.fp32_output = fp32_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None = None,
        temperature: Tensor | None = None,
    ) -> PrimeLmOutput:
        assert labels is not None, "FusedOutputLinear requires labels for chunked logprob computation"
        assert temperature is not None, "FusedOutputLinear requires per-token temperatures"

        b, s, h = hidden_states.shape
        hidden_states = hidden_states.reshape(b * s, h).contiguous()
        labels = labels.reshape(b * s).contiguous()
        inv_t = 1.0 / temperature.reshape(b * s).contiguous()  # [N]

        logprobs, entropy = _SequenceChunkedLogProbEntropyFn.apply(
            hidden_states, self.weight, labels, inv_t, self.chunk_size, self.fp32_output
        )

        logprobs = logprobs.reshape(b, s)
        entropy = entropy.reshape(b, s)
        return PrimeLmOutput(logprobs=logprobs, entropy=entropy)


class VanillaOutputLinear(torch.nn.Linear):
    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False)

    def forward(
        self, hidden_states: torch.Tensor, labels: torch.Tensor | None = None, temperature: Tensor | None = None
    ) -> PrimeLmOutput:
        # VanillaOutputLinear just returns logits - temperature scaling is done externally in train.py
        return PrimeLmOutput(logits=super().forward(hidden_states))


def _online_logsumexp_and_weighted_update(
    m: torch.Tensor, s: torch.Tensor, t: torch.Tensor, chunk_logits: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    chunk_m = torch.amax(chunk_logits, dim=-1)
    m_new = torch.maximum(m, chunk_m)
    exp_old = torch.exp(m - m_new)

    chunk_exp = torch.exp(chunk_logits - m_new.unsqueeze(-1))
    s_new = s * exp_old + chunk_exp.sum(dim=-1)
    t_new = t * exp_old + (chunk_exp * chunk_logits).sum(dim=-1)
    return m_new, s_new, t_new


def validate_fp32_lm_head_precision(device: torch.device) -> dict[str, object]:
    """Check GPU policy without mutating process-global backend settings."""
    if device.type != "cuda":
        return {}
    matmul = torch.backends.cuda.matmul
    policy = {
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "fp32_precision": getattr(matmul, "fp32_precision", "ieee"),
        "parent_fp32_precision": getattr(torch.backends, "fp32_precision", "ieee"),
        "cuda_fp32_precision": getattr(torch.backends.cuda, "fp32_precision", "none"),
        "allow_tf32": matmul.allow_tf32,
        "allow_fp16_accumulation": matmul.allow_fp16_accumulation,
        "allow_fp16_reduced_precision_reduction": matmul.allow_fp16_reduced_precision_reduction,
        "allow_bf16_reduced_precision_reduction": matmul.allow_bf16_reduced_precision_reduction,
        "rocm": torch.version.hip,
        "environment": {
            name: os.environ.get(name)
            for name in (
                "NVIDIA_TF32_OVERRIDE",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
                "HIPBLASLT_ALLOW_TF32",
                "TORCH_BLAS_PREFER_HIPBLASLT",
            )
        },
    }
    if (
        policy["float32_matmul_precision"] != "highest"
        or policy["allow_tf32"]
        or policy["fp32_precision"] not in ("ieee", "none")
        or (
            policy["fp32_precision"] == "none"
            and any(policy[name] not in ("ieee", "none") for name in ("parent_fp32_precision", "cuda_fp32_precision"))
        )
        or (torch.version.hip is None and os.environ.get("NVIDIA_TF32_OVERRIDE", "0") != "0")
    ):
        raise RuntimeError("enable_fp32_lm_head requires matmul_precision='highest' and IEEE FP32 GPU matmul")
    # These cuBLAS controls do not govern the ROCm FP32-compute path.
    if torch.version.hip is None and any(
        policy[name]
        for name in (
            "allow_fp16_accumulation",
            "allow_fp16_reduced_precision_reduction",
            "allow_bf16_reduced_precision_reduction",
        )
    ):
        raise RuntimeError(
            "enable_fp32_lm_head requires CUDA matmul allow_fp16_accumulation, "
            "allow_fp16_reduced_precision_reduction and allow_bf16_reduced_precision_reduction=False"
        )
    return policy


def _fp32_projection(hidden: Tensor, weight: Tensor) -> Tensor:
    if hidden.dtype != weight.dtype or hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("FP32 LM-head projection requires matching FP16, BF16, or FP32 operands")
    if hidden.device.type not in ("cpu", "cuda"):
        raise ValueError("FP32 LM-head projection supports CPU reference execution and CUDA/ROCm GPUs")
    validate_fp32_lm_head_precision(hidden.device)
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        if hidden.device.type == "cpu":
            return torch.mm(hidden.float(), weight.float().t())
        if hidden.dtype == torch.float32:
            return torch.mm(hidden, weight.t())
        return torch.mm(hidden, weight.t(), out_dtype=torch.float32)


def _fp32_backward(ctx, grad_logprobs: Tensor) -> tuple[Tensor | None, Tensor | None]:
    hidden, weight, labels, inv_temperature, logz = ctx.saved_tensors
    validate_fp32_lm_head_precision(hidden.device)
    needs_hidden, needs_weight = ctx.needs_input_grad[:2]
    grad_hidden = torch.zeros_like(hidden, dtype=torch.float32) if needs_hidden else None
    grad_weight = torch.empty_like(weight) if needs_weight else None
    vocab_chunk_size = min(weight.shape[0], 8192)

    with torch.autocast(device_type=hidden.device.type, enabled=False):
        for vocab_start in range(0, weight.shape[0], vocab_chunk_size):
            vocab_end = min(vocab_start + vocab_chunk_size, weight.shape[0])
            weight_chunk = weight[vocab_start:vocab_end]
            weight_float = weight_chunk.float() if needs_hidden else None
            # Keep the FP32 weight accumulator vocabulary-chunked, not V x H.
            grad_weight_chunk = torch.zeros_like(weight_chunk, dtype=torch.float32) if needs_weight else None
            for start in range(0, hidden.shape[0], ctx.chunk_size):
                end = min(start + ctx.chunk_size, hidden.shape[0])
                hidden_chunk = hidden[start:end]
                inv_t = inv_temperature[start:end].unsqueeze(-1)
                logits = _fp32_projection(hidden_chunk, weight_chunk) * inv_t
                probs = torch.exp(logits - logz[start:end].unsqueeze(-1))
                upstream = grad_logprobs[start:end].float()
                grad_logits = -upstream.unsqueeze(-1) * probs
                selected = (labels[start:end] >= vocab_start) & (labels[start:end] < vocab_end)
                if torch.any(selected):
                    indices = (labels[start:end][selected] - vocab_start).long()
                    grad_logits[selected, indices] += upstream[selected]
                grad_logits *= inv_t
                if needs_hidden:
                    grad_hidden[start:end].addmm_(grad_logits, weight_float)
                if needs_weight:
                    grad_weight_chunk.addmm_(grad_logits.t(), hidden_chunk.float())
            if needs_weight:
                grad_weight[vocab_start:vocab_end].copy_(grad_weight_chunk)
            del weight_float, grad_weight_chunk
    return grad_hidden.to(hidden.dtype) if needs_hidden else None, grad_weight


class _SequenceChunkedLogProbEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        hidden: torch.Tensor,  # [N, H]
        weight: torch.Tensor,  # [V, H]
        labels: torch.Tensor,  # [N]
        inv_temperature: torch.Tensor,  # [N]
        chunk_size: int,
        fp32_output: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns per-token logprobs and entropy by chunking over flattened sequence tokens.
        """
        assert hidden.dim() == 2, f"expected hidden [N,H], got {tuple(hidden.shape)}"
        assert weight.dim() == 2, f"expected weight [V,H], got {tuple(weight.shape)}"
        assert labels.dim() == 1, f"expected labels [N], got {tuple(labels.shape)}"
        assert inv_temperature.dim() == 1, f"expected inv_temperature [N], got {tuple(inv_temperature.shape)}"
        assert hidden.shape[0] == labels.shape[0], "hidden/labels N mismatch"
        assert hidden.shape[1] == weight.shape[1], "hidden/weight H mismatch"
        assert hidden.shape[0] == inv_temperature.shape[0], "hidden/inv_temperature N mismatch"
        assert chunk_size > 0

        device = hidden.device
        n = hidden.shape[0]
        vocab = weight.shape[0]
        vocab_chunk_size = min(vocab, 8192)
        logprobs = torch.empty((n,), device=device, dtype=torch.float32)
        entropy = torch.empty((n,), device=device, dtype=torch.float32)
        logz = torch.empty((n,), device=device, dtype=torch.float32)

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            hidden_chunk = hidden[start:end]
            labels_chunk = labels[start:end]
            inv_t_chunk = inv_temperature[start:end].unsqueeze(-1)
            token_count = end - start

            m = torch.full((token_count,), float("-inf"), device=device, dtype=torch.float32)
            s = torch.zeros((token_count,), device=device, dtype=torch.float32)
            t = torch.zeros((token_count,), device=device, dtype=torch.float32)
            target_logits = torch.zeros((token_count,), device=device, dtype=torch.float32)

            for vocab_start in range(0, vocab, vocab_chunk_size):
                vocab_end = min(vocab_start + vocab_chunk_size, vocab)
                weight_chunk = weight[vocab_start:vocab_end]
                logits_chunk = (
                    _fp32_projection(hidden_chunk, weight_chunk) if fp32_output else hidden_chunk @ weight_chunk.t()
                )
                scaled_logits = logits_chunk.to(torch.float32) * inv_t_chunk

                m, s, t = _online_logsumexp_and_weighted_update(m, s, t, scaled_logits)

                mask = (labels_chunk >= vocab_start) & (labels_chunk < vocab_end)
                if torch.any(mask):
                    idx = (labels_chunk[mask] - vocab_start).to(torch.long)
                    target_logits[mask] = scaled_logits[mask, idx]

            logz_chunk = m + torch.log(s)
            logz[start:end] = logz_chunk
            logprobs[start:end] = target_logits - logz_chunk
            entropy[start:end] = logz_chunk - (t / s)

        ctx.save_for_backward(hidden, weight, labels, inv_temperature, logz)
        ctx.chunk_size = chunk_size
        ctx.fp32_output = fp32_output

        return logprobs, entropy

    @staticmethod
    def backward(ctx, grad_logprobs: torch.Tensor, grad_entropy: torch.Tensor | None):
        assert grad_entropy is None or torch.all(grad_entropy == 0.0), (
            "Backward through entropy is not implemented in FusedOutputLinear"
        )

        if ctx.fp32_output:
            grad_hidden, grad_weight = _fp32_backward(ctx, grad_logprobs)
            return grad_hidden, grad_weight, None, None, None, None

        hidden, weight, labels, inv_temperature, logz = ctx.saved_tensors
        chunk_size: int = ctx.chunk_size

        n, _ = hidden.shape
        vocab = weight.shape[0]
        vocab_chunk_size = min(vocab, 8192)

        needs_hidden, needs_weight = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_hidden = torch.zeros_like(hidden) if needs_hidden else None
        grad_weight = torch.zeros_like(weight) if needs_weight else None

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            hidden_chunk = hidden[start:end]
            labels_chunk = labels[start:end]
            grad_chunk = grad_logprobs[start:end].to(torch.float32)
            inv_t_chunk = inv_temperature[start:end].unsqueeze(-1)
            logz_chunk = logz[start:end]

            for vocab_start in range(0, vocab, vocab_chunk_size):
                vocab_end = min(vocab_start + vocab_chunk_size, vocab)
                weight_chunk = weight[vocab_start:vocab_end]
                logits_chunk = hidden_chunk @ weight_chunk.t()
                scaled_logits = logits_chunk.to(torch.float32) * inv_t_chunk
                probs = torch.exp(scaled_logits - logz_chunk.unsqueeze(-1))

                grad_logits = (-grad_chunk).unsqueeze(-1) * probs
                mask = (labels_chunk >= vocab_start) & (labels_chunk < vocab_end)
                if torch.any(mask):
                    idx = (labels_chunk[mask] - vocab_start).to(torch.long)
                    grad_logits[mask, idx] += grad_chunk[mask]
                grad_logits = grad_logits * inv_t_chunk

                if needs_hidden:
                    grad_hidden[start:end].add_(grad_logits.to(hidden.dtype) @ weight_chunk)
                if needs_weight:
                    grad_weight[vocab_start:vocab_end].add_(grad_logits.to(weight.dtype).t() @ hidden_chunk)

        return grad_hidden, grad_weight, None, None, None, None


def inject_prime_lm_head(
    model: nn.Module,
    chunk_size: int | None = None,
    *,
    fp32_output: bool = False,
) -> None:
    """
    Inject a PrimeRL LM head into a model.

    This replaces the model's lm_head and overrides the forward method to use labels
    and temperature for chunked loss computation.

    Args:
        model: The model to wrap.
        chunk_size: When set to an int, uses FusedOutputLinear with sequence-token chunked
            logprob/entropy computation.
        fp32_output: Compute fused projection and gradient accumulation in FP32.
    """
    # Guards so we have nicer error messages when a non-standard model is used
    assert hasattr(model, "model"), f"model doesnt have backbone in model.model:\n{model}"
    assert isinstance(model.model, nn.Module), f"model.model is not a nn.Module: {type(model.model)}\n{model}"
    assert hasattr(model, "lm_head"), f"model doesnt have lm_head in model.lm_head:\n{model}"
    assert isinstance(model.lm_head, nn.Linear), f"model.lm_head is not a nn.Linear: {type(model.lm_head)}\n{model}"
    assert not hasattr(model.lm_head, "bias") or model.lm_head.bias is None, (
        f"model.lm_head.bias is not supported: {model.lm_head}\n{model}"
    )

    logger = get_logger()

    # Check for Gemma-style softcapping - dispatch to specialized implementation.
    final_logit_softcapping = get_final_logit_softcapping(model.config)
    if fp32_output and (chunk_size is None or final_logit_softcapping):
        raise ValueError("FP32 LM-head projection requires a fused head without logit softcapping")
    if final_logit_softcapping:
        from prime_rl.trainer.models.layers.lm_head_gemma import inject_gemma_lm_head

        inject_gemma_lm_head(model, chunk_size, final_logit_softcapping)
        return

    # Replace the lm_head with the appropriate wrapper
    old_lm_head = model.lm_head
    if isinstance(chunk_size, int):
        logger.info(f"Injecting chunked LM head with chunk size {chunk_size}")
        model.lm_head = FusedOutputLinear(
            in_features=old_lm_head.in_features,
            out_features=old_lm_head.out_features,
            chunk_size=chunk_size,
            fp32_output=fp32_output,
        )
    else:
        logger.info("Injecting vanilla LM head")
        model.lm_head = VanillaOutputLinear(in_features=old_lm_head.in_features, out_features=old_lm_head.out_features)
    model.lm_head.weight = old_lm_head.weight
    del old_lm_head

    _patch_model_forward(model)


def _patch_model_forward(model: nn.Module) -> None:
    # Patch the forward method to use the new lm_head with labels and temperature
    def new_forward(
        self: nn.Module,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        logits_to_keep: int = 0,
        temperature: torch.Tensor | None = None,
        **kwargs: object,
    ) -> PrimeLmOutput:
        # For VLM with images, don't create position_ids - let model compute MRoPE internally
        is_multimodal = kwargs.get("pixel_values") is not None
        if position_ids is None and not is_multimodal:
            reference_tensor = input_ids if input_ids is not None else inputs_embeds
            position_ids = torch.arange(1, reference_tensor.shape[1] + 1, device=reference_tensor.device).unsqueeze(0)
        model_kwargs = {"input_ids": input_ids, "position_ids": position_ids, **kwargs}
        if inputs_embeds is not None:
            model_kwargs["inputs_embeds"] = inputs_embeds
        outputs = self.model(**model_kwargs)
        hidden_states = outputs.last_hidden_state

        # Slice hidden states for logits_to_keep
        slice_indices = (
            slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) and logits_to_keep > 0 else slice(None)
        )

        # Pass through the wrapped lm_head
        return self.lm_head(
            hidden_states[:, slice_indices, :],
            labels[:, slice_indices] if labels is not None else None,
            temperature=temperature[:, slice_indices] if temperature is not None else None,
        )

    # Bind the new forward to the model
    model.forward = types.MethodType(new_forward, model)
