"""CPU native-port workflows; worker execution is explicitly a local fixture."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from safetensors.torch import load_file

from prime_rl.inference.request_consistency import bind_worker, reload_worker, worker_consistency_state
from prime_rl.utils import rl_observation as obs
from prime_rl.utils import sampler_readback as producer
from prime_rl.utils.exact_weight_readback import compare_weights, physical_reload, validate_load_binding


@pytest.fixture
def model_export(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_HUB_KERNELS", "NO")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=19,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(config).eval()
    path = tmp_path / "export"
    model.save_pretrained(path)
    return model, path


def config_file(tmp_path):
    path = tmp_path / "input.toml"
    path.write_text("""preserve_hf_qwen3_ops = true
enable_fp32_lm_head = false
enable_prefix_caching = false
weight_update_consistency = "request_drain"
[model]
name = "overridden-with-identified-export"
dtype = "float32"
enforce_eager = true
[parallel]
tp = 1
dp = 1
[weight_broadcast]
type = "filesystem"
[vllm_extra]
model_impl = "transformers"
attention_backend = "TRITON_ATTN"
enable_chunked_prefill = false
[env_vars]
USE_HUB_KERNELS = "NO"
TRITON_F32_DEFAULT = "ieee"
VLLM_FLOAT32_MATMUL_PRECISION = "highest"
""")
    return path


@pytest.mark.parametrize("corrupt", [False, True])
def test_fresh_engine_explicit_reload_readback_and_close(model_export, tmp_path, monkeypatch, corrupt):
    model, export = model_export
    output = tmp_path / "diagnostic"
    output.mkdir()
    binding, config = producer.prepare(config_file(tmp_path), export, output, 7)
    for name, value in config.env_vars.items():
        monkeypatch.setenv(name, value)
    value = NS(
        rank=0,
        model_runner=NS(model=model, model_config=NS(model=str(export))),
        vllm_config=NS(
            parallel_config=NS(data_parallel_size=1, pipeline_parallel_size=1, tensor_parallel_size=1),
            model_config=NS(quantization=None, hf_config=model.config),
            lora_config=None,
            speculative_config=None,
            kv_transfer_config=None,
        ),
    )
    value.request_consistency_synchronize = lambda: None

    def load(path):
        with physical_reload(value), obs.observe_reload(value, path, model):
            model.load_state_dict(load_file(Path(path) / "model.safetensors"))
            if corrupt:
                with torch.no_grad():
                    model.model.embed_tokens.weight[0, 1] += 2**-20

    value.update_weights_from_path = load
    events = []

    class Engine:
        output_processor = NS(request_states={})
        paused = False

        async def collective_rpc(self, method, args=()):
            if method == "request_consistency_bind":
                return [bind_worker(value, *args)]
            if method == "rl_observation_state":
                return [obs.worker_state(value)]
            if method == "request_consistent_update_weights":
                assert self.paused
                return [reload_worker(value, *args)]
            assert method == "request_consistency_exact_readback" and self.paused
            expected, scope, directory, kind = args
            before = worker_consistency_state(value)
            physical = getattr(value, "_prime_physical_load", {"generation": 0, "complete": True})
            validate_load_binding(before, expected, physical, scope)
            report = compare_weights(
                export, model.state_dict(keep_vars=True), scope=scope, padding={}, artifact_kind=kind
            )
            report.update(before=before, after=before, physical_load=physical, runtime={"simulation": True})
            Path(directory).mkdir(parents=True)
            producer.save(Path(directory) / "report.json", report)
            events.append(("readback", before["generation"]))
            return [report]

        async def pause_generation(self, **kwargs):
            self.paused = True
            events.append(("pause", None))

        async def resume_generation(self):
            self.paused = False
            events.append(("resume", None))

        async def reset_prefix_cache(self, **kwargs):
            events.append(("reset", None))
            return True

    engine = Engine()
    if corrupt:
        with pytest.raises(RuntimeError, match="FP32 bytes differ"):
            asyncio.run(producer.run_engine(engine, export=export, step=7, output=output, timeout_s=5))
        assert engine.paused and events.count(("resume", None)) == 1
    else:
        result = asyncio.run(producer.run_engine(engine, export=export, step=7, output=output, timeout_s=5))
        assert result["reload_request"]["step"] == 7 and result["reload_request"]["expected_generation"] == 0
        assert result["closure"]["generation"] == 1 and result["closure"]["status"] == "closed"
        assert result["checkpoint_manifest"]["content_sha256"] == binding["checkpoint_sha256"]
        assert events == [
            ("pause", None),
            ("readback", 0),
            ("resume", None),
            ("pause", None),
            ("readback", 1),
            ("reset", None),
            ("resume", None),
            ("pause", None),
        ]
        journals = obs.read_journals(output / "observations")
        ack = next(row for row in journals if row["receipt"] == result["acknowledgement_receipt"])
        assert ack["event"] == "sampler_readback_close_acknowledged"
        assert ack["payload"]["closure_receipt"] == result["closure"]["closure_receipt"]
        assert ack["payload"]["worker_report_content_sha256"] == result["worker_report"]["content_sha256"]


@pytest.mark.parametrize("change", ["bf16", "async", "tp2", "metadata"])
def test_preparation_rejects_unsupported_final_readback(model_export, tmp_path, change):
    _, export = model_export
    path = config_file(tmp_path)
    if change == "metadata":
        cfg = json.loads((export / "config.json").read_text())
        cfg["torch_dtype"] = "bfloat16"
        (export / "config.json").write_text(json.dumps(cfg))
    else:
        old, new = {
            "bf16": ('dtype = "float32"', 'dtype = "bfloat16"'),
            "async": ('"request_drain"', '"async"'),
            "tp2": ("tp = 1", "tp = 2"),
        }[change]
        path.write_text(path.read_text().replace(old, new))
    output = tmp_path / "result"
    output.mkdir()
    with pytest.raises(ValueError):
        producer.prepare(path, export, output, 7)


def test_atomic_result_never_replaces_existing_evidence(tmp_path):
    path = tmp_path / "report.json"
    producer.save(path, {"status": "failed"})
    with pytest.raises(FileExistsError):
        producer.save(path, {"status": "passed"})
    assert json.loads(path.read_text()) == {"status": "failed"}


def test_inspector_requires_native_operation_and_close(tmp_path):
    inspector = producer.ReadbackInspector(tmp_path)
    with pytest.raises(producer.Incomplete):
        inspector.scan(final=True)
    producer.save(tmp_path / "operation.json", {"status": "failed", "error": "native readback incomplete"})
    with pytest.raises(producer.Stop, match="incomplete"):
        inspector.scan(final=True)
