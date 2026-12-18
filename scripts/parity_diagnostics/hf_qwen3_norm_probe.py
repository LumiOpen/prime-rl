"""Run on one allocated GPU: actual vLLM norm dispatch versus actual HF Qwen3."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import torch
import transformers
import vllm
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import RMSNorm

from prime_rl.inference.hf_qwen3_norm import hf_qwen3_rms_norm, monkey_patch_hf_qwen3_rms_norm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local Qwen3 checkpoint config; no weight loading")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This native probe requires an allocated CUDA/ROCm GPU")
    config = VllmConfig(model_config=ModelConfig(model=args.model, dtype="bfloat16", enforce_eager=True))
    monkey_patch_hf_qwen3_rms_norm()
    rows = []
    for enabled in (True, False):
        config.additional_config = {"hf_qwen3_rms_norm": enabled}
        with set_current_vllm_config(config):
            for shape in ((8, 4096), (3, 4, 128)):
                native = RMSNorm(shape[-1], eps=1e-6, dtype=torch.bfloat16).cuda()
                assert getattr(native, "_prime_hf_qwen3_norm_enabled", False) is enabled
                hf = Qwen3RMSNorm(shape[-1], eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
                torch.manual_seed(2187)
                with torch.no_grad():
                    native.weight.copy_(1 + torch.randn(shape[-1], device="cuda") * 0.2)
                    hf.weight.copy_(native.weight)
                for strided in (False, True):
                    if strided and not enabled:
                        continue
                    x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
                    if strided:
                        backing = torch.empty(*shape[:-1], 2 * shape[-1], dtype=x.dtype, device=x.device)
                        backing[..., ::2] = x
                        x = backing[..., ::2]
                    for residual in (False, True):
                        delta = torch.randn_like(x) if residual else None
                        rounded = x.clone() if delta is None else x + delta
                        expected = hf(rounded)
                        with torch.no_grad():
                            output = native(x.clone(memory_format=torch.preserve_format) if not strided else x,
                                            None if delta is None else delta.clone())
                        result = output[0] if residual else output
                        equal = torch.equal(result, expected)
                        residual_equal = not residual or torch.equal(output[1], rounded)
                        if enabled and not (equal and residual_equal):
                            raise AssertionError(f"HF norm mismatch: {shape=}, {strided=}, {residual=}")
                        rows.append(dict(enabled=enabled, shape=shape, strided=strided, residual=residual,
                                         equal_hf=equal, residual_equal=residual_equal,
                                         max_abs_delta=(result.float() - expected.float()).abs().max().item()))
    result = dict(schema="prime-rl.hf-qwen3-norm-probe.v1", torch=torch.__version__,
                  transformers=transformers.__version__, vllm=vllm.__version__,
                  device=torch.cuda.get_device_name(), rows=rows,
                  sources={name: hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()
                           for name, cls in (("hf", Qwen3RMSNorm), ("vllm", RMSNorm), ("patch", hf_qwen3_rms_norm))})
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
