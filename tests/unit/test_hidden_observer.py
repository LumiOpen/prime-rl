import asyncio
import hashlib
import json
from types import SimpleNamespace as NS

import pytest
import torch
from safetensors.torch import load_file

from prime_rl.utils import parity_capture as capture
from prime_rl.utils.hidden_observer import HiddenObserver
from prime_rl.utils.parity_capture import hidden_vectors_enabled


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(17, 8)
        self.norm = torch.nn.RMSNorm(8)

    def forward(self, ids):
        return self.norm(self.embed(ids))


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Backbone()
        self.head = torch.nn.Linear(8, 17)

    def forward(self, input_ids, position_ids=None):
        return self.head(self.model(input_ids))


def read_capture(root, number=1):
    metadata = json.loads((root / f"forward-{number:06d}.json").read_text())
    path = root / metadata["tensor_file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["tensor_sha256"]
    return metadata, load_file(path)


def test_hooks_preserve_exact_outputs_gradients_and_rng(tmp_path):
    torch.manual_seed(12)
    model = Policy()
    ids = torch.tensor([[1, 7, 3, 9]])
    positions = torch.arange(4).unsqueeze(0)
    baseline = model(ids, position_ids=positions)
    baseline_hidden = model.model(ids).detach().clone()
    baseline.square().sum().backward()
    baseline_gradients = {name: p.grad.clone() for name, p in model.named_parameters()}
    model.zero_grad()
    observer = HiddenObserver(model, tmp_path / "capture", {"checkpoint": "A"})
    rng = torch.get_rng_state().clone()
    actual = model(ids, position_ids=positions)
    actual.square().sum().backward()
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(baseline, actual)
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter.grad, baseline_gradients[name])
    metadata, tensors = read_capture(tmp_path / "capture")
    assert metadata["forward_completed"] is True
    assert metadata["identity"]["checkpoint"] == "A"
    assert torch.equal(tensors["input_ids"], ids)
    assert torch.equal(tensors["positions"], positions)
    assert torch.equal(tensors["norm_input"], model.model.embed(ids).detach())
    assert torch.equal(tensors["norm_output"], baseline_hidden)
    # No view into caller storage and no autograd graph is retained by the capture.
    ids.fill_(0)
    assert tensors["input_ids"][0, 0] == 1
    assert not any(value.requires_grad for value in tensors.values())
    observer.close()
    model(torch.ones_like(ids), position_ids=positions)
    assert len(list((tmp_path / "capture").glob("forward-*.json"))) == 1


class ResidualNorm(torch.nn.Module):
    def forward(self, x, residual):
        residual.add_(x)
        x.copy_(residual / 2)
        return x, residual


class Sampler(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.norm = ResidualNorm()

    def forward(self, input_ids, positions):
        hidden = input_ids.float().unsqueeze(-1).expand(-1, 3).clone()
        residual = torch.full_like(hidden, 3)
        return self.model.norm(hidden, residual)[0]


def test_sampler_residual_inputs_are_saved_before_inplace_norm(tmp_path):
    model = Sampler()
    ids, positions = torch.tensor([4, 7, 9]), torch.tensor([100, 101, 102])
    baseline = model(ids, positions)
    observer = HiddenObserver(model, tmp_path / "capture", {"rank": 2}, sampler=True)
    actual = model(ids, positions)
    metadata, tensors = read_capture(tmp_path / "capture")
    assert torch.equal(actual, baseline)
    assert torch.equal(tensors["norm_input"][:, 0], ids.float())
    assert torch.equal(tensors["norm_residual"], torch.full((3, 3), 3.0))
    assert torch.equal(tensors["norm_output"], actual)
    assert torch.equal(tensors["norm_output_residual"], actual * 2)
    assert torch.equal(tensors["positions"], positions)
    assert metadata["tensors"]["norm_input"]["shape"] == [3, 3]
    observer.close()


def test_original_strided_layout_survives_contiguous_cpu_snapshot(tmp_path):
    model = Sampler()
    hidden = torch.arange(18, dtype=torch.bfloat16).reshape(3, 6)[:, ::2]
    residual = torch.full((3, 6), 3, dtype=torch.bfloat16)[:, ::2]
    model.forward = lambda input_ids, positions: model.model.norm(hidden, residual)[0]
    observer = HiddenObserver(model, tmp_path / "strided", {}, sampler=True)
    ids, positions = torch.tensor([4, 7, 9]), torch.tensor([100, 101, 102])
    model(ids, positions)
    record, tensors = read_capture(tmp_path / "strided")
    for name in ("norm_input", "norm_residual", "norm_output", "norm_output_residual"):
        assert record["source_layout"][name] == {
            "shape": [3, 3],
            "stride": [6, 2],
            "is_contiguous": False,
            "dtype": "torch.bfloat16",
            "device": "cpu",
        }
        assert tensors[name].is_contiguous()
    assert record["source_layout"]["input_ids"]["is_contiguous"] is True
    assert record["source_layout"]["positions"]["stride"] == [1]
    assert record["source_layout"]["norm_input"]["stride"] != list(tensors["norm_input"].stride())
    observer.close()


def test_positions_broadcast_over_batch_without_guessing_offsets(tmp_path):
    model = Policy()
    observer = HiddenObserver(model, tmp_path / "capture", {})
    ids, positions = torch.tensor([[1, 2], [3, 4]]), torch.tensor([[0, 1]])
    model(ids, position_ids=positions)
    _, tensors = read_capture(tmp_path / "capture")
    assert torch.equal(tensors["positions"], positions.expand(2, 2))
    observer.close()


def test_missing_explicit_positions_refused(tmp_path):
    model = Policy()
    observer = HiddenObserver(model, tmp_path / "capture", {})
    with pytest.raises(ValueError, match="explicit token positions"):
        model(torch.tensor([[1, 2]]))
    assert observer.active is None
    observer.close()


def test_capture_directory_never_overwrites_previous_evidence(tmp_path):
    with pytest.raises(FileExistsError):
        HiddenObserver(Policy(), tmp_path, {})


def test_missing_final_norm_is_explicit(tmp_path):
    with pytest.raises(ValueError, match="model.model.norm"):
        HiddenObserver(torch.nn.Identity(), tmp_path / "capture", {})


def test_original_forward_exception_survives_and_failed_capture_is_marked(tmp_path):
    model = Policy()
    observer = HiddenObserver(model, tmp_path / "capture", {})
    original = model.head.forward
    model.head.forward = lambda hidden: (_ for _ in ()).throw(RuntimeError("original forward failure"))
    with pytest.raises(RuntimeError, match="original forward failure"):
        model(torch.tensor([[1, 2]]), position_ids=torch.tensor([[0, 1]]))
    metadata, tensors = read_capture(tmp_path / "capture")
    assert metadata["forward_completed"] is False
    assert "norm_output" in tensors
    assert observer.active is None
    model.head.forward = original
    model(torch.tensor([[1, 2]]), position_ids=torch.tensor([[0, 1]]))
    assert read_capture(tmp_path / "capture", 2)[0]["forward_completed"] is True
    observer.close()


def test_bad_norm_shape_is_not_silently_aligned(tmp_path):
    model = Policy()
    model.model.norm = torch.nn.Flatten(0, 1)
    observer = HiddenObserver(model, tmp_path / "capture", {})
    with pytest.raises(ValueError, match="align exactly"):
        model(torch.tensor([[1, 2]]), position_ids=torch.tensor([[0, 1]]))
    record, _ = read_capture(tmp_path / "capture")
    assert record["forward_completed"] is False
    assert "align exactly" in record["capture_error"]
    observer.close()


@pytest.mark.parametrize("positions", [torch.tensor(1), torch.tensor([1]), torch.tensor([[1]])])
def test_position_broadcast_never_fabricates_sequence_positions(tmp_path, positions):
    model = Policy()
    observer = HiddenObserver(model, tmp_path / "capture", {})
    with pytest.raises(ValueError, match="only a shared complete batch row"):
        model(torch.tensor([[1, 2]]), position_ids=positions)
    observer.close()


def test_identity_is_frozen_and_invalid_identity_fails_before_attach(tmp_path):
    model = Policy()
    with pytest.raises(TypeError):
        HiddenObserver(model, tmp_path / "invalid", {"path": tmp_path})
    assert not (tmp_path / "invalid").exists()
    identity = {"checkpoint": {"digest": "original"}}
    observer = HiddenObserver(model, tmp_path / "capture", identity)
    identity["checkpoint"]["digest"] = "changed"
    model(torch.tensor([[1, 2]]), position_ids=torch.tensor([[0, 1]]))
    assert read_capture(tmp_path / "capture")[0]["identity"]["checkpoint"]["digest"] == "original"
    assert json.loads((tmp_path / "capture/observer.json").read_text())["attached"] is True
    observer.close()


def test_successful_model_cannot_skip_final_norm_observation(tmp_path):
    model = Policy()
    model.forward = lambda input_ids, position_ids: model.head(model.model.embed(input_ids))
    observer = HiddenObserver(model, tmp_path / "capture", {})
    with pytest.raises(ValueError, match="complete final norm observation"):
        model(torch.tensor([[1, 2]]), position_ids=torch.tensor([[0, 1]]))
    assert read_capture(tmp_path / "capture")[0]["forward_completed"] is False
    observer.close()


@pytest.mark.parametrize("value", [None, 1, "true"])
def test_hidden_vector_flag_requires_boolean(value):
    with pytest.raises(ValueError, match="must be boolean"):
        hidden_vectors_enabled({"capture_hidden_vectors": value})


def test_hidden_observer_is_disabled_by_default():
    assert hidden_vectors_enabled({}) is False
    assert hidden_vectors_enabled({"capture_hidden_vectors": True}) is True


def test_native_qwen3_bf16_hooks_preserve_logits_gradients_and_rng(tmp_path):
    from transformers import AutoModelForCausalLM, Qwen3Config

    torch.manual_seed(1256)
    config = Qwen3Config(
        vocab_size=257,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        attention_dropout=0.0,
        use_cache=False,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 20000000},
    )
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    expected_inv_freq = 1.0 / (20000000 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16))
    assert torch.equal(model.model.rotary_emb.inv_freq, expected_inv_freq)
    ids = torch.tensor([[1, 4, 9, 252, 6, 7, 256, 124]])
    positions = torch.arange(ids.shape[1]).unsqueeze(0) + 1090
    baseline = model(ids, position_ids=positions).logits
    baseline.float().square().mean().backward()
    gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    observer = HiddenObserver(model, tmp_path / "qwen3", {"scope": "synthetic CPU hook mechanics"})
    rng = torch.get_rng_state().clone()
    actual = model(ids, position_ids=positions).logits
    actual.float().square().mean().backward()
    assert torch.equal(baseline, actual)
    assert all(torch.equal(parameter.grad, gradients[name]) for name, parameter in model.named_parameters())
    assert torch.equal(rng, torch.get_rng_state())
    record, tensors = read_capture(tmp_path / "qwen3")
    assert record["identity"]["norm_epsilon"] == 1e-6
    assert torch.equal(tensors["positions"], positions)
    assert tensors["norm_output"].dtype == torch.bfloat16
    observer.close()


def parity_assets(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors").write_bytes(b"CPU attach-path fixture; not model weights")
    files = {p.name: capture.file_digest(p) for p in checkpoint.iterdir()}
    for path in [*checkpoint.iterdir(), checkpoint]:
        path.chmod(0o555 if path.is_dir() else 0o444)
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer_config.json").write_text(json.dumps({"chat_template": "fixture"}))
    tokenizer_files = {"tokenizer_config.json": capture.file_digest(tokenizer / "tokenizer_config.json")}
    plan = {
        "schema_version": 1,
        "kind": "prime_rl_parity_plan",
        "simulation": True,
        "capture_hidden_vectors": True,
        "phases": {phase: {"checkpoint": "A", "policy_version": 0} for phase in ("fixed", "reloaded", "rollout")},
        "checkpoints": {"A": {"directory": str(checkpoint), "files": files, "read_only": True}},
        "tokenizer_asset": {"directory": str(tokenizer), "files": tokenizer_files},
        "tokenizer": capture.digest(tokenizer_files),
        "chat_template": capture.digest("fixture"),
        "sampler_worker_ranks": [0],
        "trainer_ranks": [0, 1, 2, 3],
        "runtime": {
            "sampler": {
                "effective_config": {
                    "dtype": "torch.bfloat16",
                    "quantization": None,
                    "tp_size": 1,
                    "prefix_caching": True,
                    "kv_cache_dtype": "auto",
                }
            }
        },
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    monkeypatch.setenv("PRIME_RL_PARITY_PLAN", str(plan_path))
    monkeypatch.setenv("PRIME_RL_PARITY_PHASE", "fixed")
    monkeypatch.setenv("PRIME_RL_PARITY_OUTPUT", str(tmp_path / "output"))
    return plan, plan_path, checkpoint, tokenizer


def test_native_trainer_attach_uses_distinct_rank_journals(tmp_path, monkeypatch):
    _, _, checkpoint, tokenizer = parity_assets(tmp_path, monkeypatch)
    model_config = {"name": str(checkpoint), "compile": None}
    config = NS(
        max_concurrent_runs=1,
        max_steps=1,
        enable_token_export=True,
        optim=NS(lr=0),
        model=NS(**model_config, cp=1, lora=None, debug=NS(random_init=False)),
        weight_broadcast=NS(type="filesystem"),
        ckpt=None,
        tokenizer=NS(name=str(tokenizer)),
        model_dump=lambda **kwargs: {"model": model_config},
    )
    for rank in range(4):
        model = Policy()
        journal = capture.trainer_start(config, NS(rank=rank))
        capture.trainer_loaded(journal, config, model)
        capture.trainer_forward_start(journal, 1, 0, [2])
        expected_receipt = journal.active["receipt"]
        model(torch.tensor([[1, 2]]), position_ids=torch.tensor([[0, 1]]))
        capture.trainer_forward_end(journal)
        path = tmp_path / f"output/hidden/fixed/trainer-{rank}"
        record, _ = read_capture(path)
        assert record["identity"]["engine_id"] == f"trainer-{rank}"
        assert record["identity"]["loaded_receipt"] == journal.ack["receipt"]
        assert record["forward_context"]["forward_start_receipt"] == expected_receipt
        assert record["forward_context"]["step"] == 1
        assert record["forward_context"]["micro_step"] == 0
        assert journal._hidden_observer.context is None
        journal._hidden_observer.close()
        journal.file.close()


def test_native_sampler_attach_reload_disable_and_failure_state(tmp_path, monkeypatch):
    plan, plan_path, checkpoint, tokenizer = parity_assets(tmp_path, monkeypatch)
    model = Sampler()
    worker = NS(
        rank=0,
        model_runner=NS(model=model),
        load_config=NS(load_format="safetensors"),
        vllm_config=NS(
            model_config=NS(
                tokenizer=str(tokenizer),
                dtype=torch.bfloat16,
                quantization=None,
                logprobs_mode="raw_logprobs",
                enforce_eager=True,
                logits_processors=None,
            ),
            parallel_config=NS(data_parallel_size=1, pipeline_parallel_size=1, tensor_parallel_size=1),
            cache_config=NS(enable_prefix_caching=True, cache_dtype="auto"),
            compilation_config=NS(mode=0),
            speculative_config=None,
            lora_config=None,
            kv_transfer_config=None,
        ),
    )
    with monkeypatch.context() as isolated:
        isolated.delenv(capture.ENV)
        assert capture.settings() is None
        native = capture.validate_worker_runtime(worker, plan, require_eager=True)
        assert native["compilation_mode"] == 0 and native["tp_size"] == 1
        assert not hasattr(worker, "_prime_parity_generation")
    with monkeypatch.context() as fp32:
        from prime_rl.inference import hf_transformers_ops

        seen = []
        fp32.setattr(worker.vllm_config.model_config, "dtype", torch.float32)
        fp32.setitem(plan["runtime"]["sampler"]["effective_config"], "dtype", "torch.float32")
        fp32.setattr(
            hf_transformers_ops, "fp32_sampler_runtime", lambda actual: seen.append(actual) or {"rank": actual.rank}
        )
        native = capture.validate_worker_runtime(worker, plan, require_eager=True)
        assert seen == [worker] and native["fp32_runtime"] == {"rank": worker.rank}
    for generation in (1, 2):
        journal = capture.Journal(plan, "fixed", "sampler", f"sampler-fixture-{generation}")
        started = journal.begin("load", {"path": str(checkpoint)})
        before = capture.worker_load_start(str(checkpoint), "fixed", started["receipt"])
        result = capture.worker_load_complete(worker, str(checkpoint), before)
        journal.loaded(before["checkpoint"], {"workers": [result]})
        journal.start_forward({"case_id": "fixture"})
        context = capture.forward_observation_context(journal, case_id="fixture", mode="fixed_score")
        journal._hidden_context = context
        assert capture.worker_hidden_context(worker, context)["forward_context"] == context
        model(input_ids=torch.tensor([1, 2]), positions=torch.tensor([1024, 1025]))
        journal.end_forward()
        with pytest.raises(ValueError, match="concurrent or previously failed"):
            journal.start_forward({"case_id": "too-early"})

        async def rpc(method, args):
            assert method == "parity_hidden_context"
            return [capture.worker_hidden_context(worker, *args)]

        asyncio.run(capture.sampler_cleanup(NS(collective_rpc=rpc), journal))
        assert worker._prime_hidden_observer.context is None and journal._hidden_context is None
        journal.start_forward({"case_id": "next-request"})
        journal.end_forward()
        journal.file.close()
        record, _ = read_capture(tmp_path / f"output/hidden/fixed/sampler-0/generation-{generation}")
        assert record["identity"]["generation"] == generation
        assert record["forward_context"] == context
        assert capture.worker_state(worker) == result
    prior = worker._prime_hidden_observer
    (tmp_path / "output/hidden/fixed/sampler-0/generation-3").mkdir()
    with pytest.raises(FileExistsError):
        capture.worker_load_complete(worker, str(checkpoint), before)
    assert not prior.handles and worker._prime_hidden_observer is None
    model(input_ids=torch.tensor([1, 2]), positions=torch.tensor([1024, 1025]))
    assert len(list((tmp_path / "output/hidden/fixed/sampler-0/generation-2").glob("forward-*.json"))) == 1
    with pytest.raises(ValueError, match="no acknowledged"):
        capture.worker_state(worker)

    plan["capture_hidden_vectors"] = False
    plan_path.write_text(json.dumps(plan))
    capture.worker_load_complete(worker, str(checkpoint), before)
    assert worker._prime_hidden_observer is None and not prior.handles
    plan["capture_hidden_vectors"] = True
    plan_path.write_text(json.dumps(plan))
    worker.vllm_config.model_config.enforce_eager = False
    with pytest.raises(ValueError, match="eager sampler"):
        capture.worker_load_complete(worker, str(checkpoint), before)
    with pytest.raises(ValueError, match="no acknowledged"):
        capture.worker_state(worker)
    worker.vllm_config.model_config.enforce_eager = True
    worker.vllm_config.compilation_config.mode = 1
    with pytest.raises(ValueError, match="compilation mode NONE"):
        capture.worker_load_complete(worker, str(checkpoint), before)
    worker.vllm_config.compilation_config.mode = 0
    capture.worker_load_complete(worker, str(checkpoint), before)
    prior = worker._prime_hidden_observer
    capture.worker_invalidate_capture(worker)
    assert not prior.handles and worker._prime_hidden_observer is None
    with pytest.raises(ValueError, match="no acknowledged"):
        capture.worker_state(worker)
    model(input_ids=torch.tensor([1, 2]), positions=torch.tensor([1024, 1025]))
    capture.worker_load_complete(worker, str(checkpoint), before)
    prior = worker._prime_hidden_observer
    capture.worker_load_complete(worker, str(checkpoint), None)
    assert worker._prime_hidden_observer is None and not prior.handles
    with pytest.raises(ValueError, match="no acknowledged"):
        capture.worker_state(worker)


def test_context_snapshot_and_single_flight_are_required(tmp_path):
    model = Policy()
    observer = HiddenObserver(model, tmp_path / "context", {}, require_context=True)
    ids, positions = torch.tensor([[1, 2]]), torch.tensor([[0, 1]])
    with pytest.raises(ValueError, match="bound journal"):
        model(ids, position_ids=positions)
    context = {"forward_start_receipt": "sha256:request-1", "nested": {"case": "original"}}
    observer.set_context(context)
    context["nested"]["case"] = "changed"
    with pytest.raises(ValueError, match="idle, unbound"):
        observer.set_context(context)
    with pytest.raises(ValueError, match="different hidden observer request"):
        observer.clear_context("sha256:other-request")
    model(ids, position_ids=positions)
    model(ids, position_ids=positions)
    for number in (1, 2):
        assert read_capture(tmp_path / "context", number)[0]["forward_context"]["nested"]["case"] == "original"
    observer.clear_context("sha256:request-1")
    assert observer.context is None
    observer.close()


@pytest.mark.parametrize("fault", [None, "missing_worker", "wrong_receipt"])
def test_all_sampler_workers_must_acknowledge_identical_context(fault):
    context = {"forward_start_receipt": "sha256:request", "case_id": "english"}
    events = []
    journal = NS(
        plan={"capture_hidden_vectors": True},
        _hidden_context=context,
        failed=False,
        ack={"payload": {"workers": [{"rank": rank, "generation": 2} for rank in range(4)]}},
        emit=lambda event, payload: events.append((event, payload)),
    )

    async def rpc(method, args):
        assert method == "parity_hidden_context"
        sent, clear = args
        values = [
            {"rank": rank, "generation": 2, "forward_context": None if clear else dict(sent)} for rank in range(4)
        ]
        if fault == "missing_worker":
            values.pop()
        elif fault == "wrong_receipt":
            values[0]["forward_context"] = {"forward_start_receipt": "sha256:other"}
        return values

    engine = NS(collective_rpc=rpc)
    if fault is not None:
        with pytest.raises(ValueError, match="not all sampler workers"):
            asyncio.run(capture.sampler_hidden_context(engine, journal))
        assert not events
    else:
        asyncio.run(capture.sampler_hidden_context(engine, journal))
        asyncio.run(capture.sampler_hidden_context(engine, journal, clear=True))
        assert journal._hidden_context is None
        assert [event for event, _ in events] == ["hidden_context_bound", "hidden_context_cleared"]


@pytest.mark.parametrize("already_failed", [False, True])
def test_context_cleanup_preserves_original_failure_and_marks_cleanup_failure(already_failed):
    failures = []
    journal = NS(
        plan={"capture_hidden_vectors": True},
        _hidden_context={"forward_start_receipt": "sha256:request"},
        failed=already_failed,
        fail=failures.append,
    )

    async def rpc(method, args):
        raise RuntimeError("context cleanup failed")

    if already_failed:
        asyncio.run(capture.sampler_cleanup(NS(collective_rpc=rpc), journal))
    else:
        with pytest.raises(RuntimeError, match="context cleanup failed"):
            asyncio.run(capture.sampler_cleanup(NS(collective_rpc=rpc), journal))
    assert len(failures) == 1
    assert journal._hidden_context is not None
