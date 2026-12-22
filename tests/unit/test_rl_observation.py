import asyncio
import copy
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import msgspec
import pytest
import torch

from prime_rl.transport.types import TrainingBatch, TrainingSample
from prime_rl.utils import rl_observation as obs


@pytest.fixture
def observed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(obs.ENV, str(tmp_path / "audit"))
    monkeypatch.setenv(obs.ID_ENV, str(uuid.uuid4()))
    monkeypatch.delenv("PRIME_RL_OBSERVATION_REQUIRED", raising=False)
    return tmp_path / "audit"


def model_worker(tmp_path):
    from safetensors.torch import save_file

    source = tmp_path / "source"
    source.mkdir()
    save_file({"weight": torch.ones(2, 3)}, str(source / "model.safetensors"))
    model = torch.nn.Linear(3, 2, bias=False)
    return (
        SimpleNamespace(
            rank=0,
            model_runner=SimpleNamespace(model=model, model_config=SimpleNamespace(model=str(source))),
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(data_parallel_size=1, pipeline_parallel_size=1, tensor_parallel_size=1),
                lora_config=None,
                speculative_config=None,
                kv_transfer_config=None,
            ),
        ),
        model,
        source,
    )


def reload_broadcast(worker, model, step):
    from safetensors.torch import load_file, save_file

    path = Path("run") / "broadcasts" / f"step_{step}"
    path.mkdir(parents=True)
    save_file(
        {name: parameter.detach() + 1 for name, parameter in model.named_parameters()}, path / "model.safetensors"
    )
    obs.observe_broadcast(path, "run", step, "test-run")
    with obs.observe_reload(worker, path, model):
        model.load_state_dict(load_file(path / "model.safetensors"))


def sample():
    return TrainingSample(
        token_ids=[1, 2, 3],
        mask=[False, False, True],
        logprobs=[0.0, 0.0, -0.125],
        temperatures=[1.0] * 3,
        env_name="test",
    )


def record_batch(step, samples, exported=None):
    wire = msgspec.msgpack.encode(TrainingBatch(examples=samples, step=step))
    obs.observe_batch("batch_sent", wire, f"run/rollouts/step_{step}/train_rollouts.bin")
    obs.observe_batch("batch_received", wire, f"run/rollouts/step_{step}/train_rollouts.bin")
    for idx, s in enumerate(samples if exported is None else exported):
        obs.observe_export(
            {
                "step": step,
                "export_step": step,
                "rank": 0,
                "micro_step": 0,
                "export_sequence_idx": idx,
                "run_id": "test-run",
                "token_ids": s.token_ids,
                "loss_mask": s.mask,
                "inference_logprobs": s.logprobs,
            }
        )


def record_request(worker, s, identity="r1", change_during_request=False, consistency=None, prompt_len=2):
    class Engine:
        async def collective_rpc(self, method):
            assert method == "rl_observation_state"
            return [copy.deepcopy(obs.worker_state(worker))]

    async def run():
        engine = Engine()
        request = SimpleNamespace(stream=False, features=None, token_ids=s.token_ids[:prompt_len], cache_salt="1")
        context = await obs.request_started(engine, request, identity, consistency=consistency)
        if change_during_request:
            worker._prime_rl_observation = {**worker._prime_rl_observation, "generation": 999}
        result = SimpleNamespace(
            token_ids=s.token_ids[prompt_len:],
            logprobs=[
                {token: SimpleNamespace(logprob=value)}
                for token, value in zip(s.token_ids[prompt_len:], s.logprobs[prompt_len:], strict=True)
            ],
        )
        await obs.request_completed(engine, context, SimpleNamespace(outputs=[result]))

    asyncio.run(run())


def test_disabled_observation_does_no_work(tmp_path, monkeypatch):
    monkeypatch.delenv(obs.ENV, raising=False)
    assert obs.audit(lambda: pytest.fail("must not run")) is None
    with obs.observe_reload(None, None, None):
        pass
    assert not list(tmp_path.iterdir())


def test_default_observer_import_does_not_import_runtime_frameworks():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import prime_rl.utils.rl_observation; assert not {'torch', 'vllm', 'transformers'} & sys.modules.keys()",
        ],
        check=True,
    )


def test_optional_errors_do_not_fail_execution_but_required_errors_do(observed, monkeypatch, caplog):
    assert obs.audit(lambda: 1 / 0) is None
    assert "observation incomplete" in caplog.text
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")
    with pytest.raises(obs.ObservationError, match="division"):
        obs.audit(lambda: 1 / 0)


def test_receipts_detect_modification_and_order(observed):
    obs.emit("first", value=1)
    obs.emit("second", value=2)
    assert len(obs.read_journals(observed)) == 2
    path = next(observed.glob("*.jsonl"))
    text = path.read_text().replace('"value": 2', '"value": 3')
    path.write_text(text)
    with pytest.raises(ValueError, match="invalid observation journal"):
        obs.read_journals(observed)


def test_one_process_writer_serializes_threads_and_rejects_copied_journal(observed):
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda n: obs.emit("thread", n=n), range(24)))
    assert len(list(observed.glob("*.jsonl"))) == 1
    assert [r["sequence"] for r in obs.read_journals(observed)] == list(range(24))
    path = next(observed.glob("*.jsonl"))
    (observed / "duplicate.jsonl").write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="invalid observation journal"):
        obs.read_journals(observed)


def test_source_manifest_hashes_all_shards_and_detects_change(tmp_path):
    _, _, source = model_worker(tmp_path)
    (source / "model-2.safetensors").write_bytes(b"second shard")
    manifest = obs.checkpoint_manifest(source)
    assert set(manifest["files"]) == {"model.safetensors", "model-2.safetensors"}
    (source / "model-2.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="bytes changed during weight load"):
        obs.unchanged_manifest(manifest)


def test_source_byte_change_with_preserved_size_and_mtime_is_rejected(tmp_path):
    import os

    _, _, source = model_worker(tmp_path)
    path = source / "model.safetensors"
    before = path.stat()
    manifest = obs.checkpoint_manifest(source)
    content = bytearray(path.read_bytes())
    content[-1] ^= 1
    path.write_bytes(content)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="bytes changed"):
        obs.unchanged_manifest(manifest)


@pytest.mark.parametrize("change", [False, True])
def test_successful_reload_scopes_sampled_change(observed, tmp_path, change):
    worker, model, source = model_worker(tmp_path)
    with obs.observe_reload(worker, source, model):
        if change:
            with torch.no_grad():
                model.weight.add_(1)
    state = obs.worker_state(worker)
    assert state["generation"] == 1
    row = next(r for r in obs.read_journals(observed) if r["event"] == "worker_load_completed")
    assert row["payload"]["sampled_change"] == ("observed" if change else "inconclusive")


def test_failed_reload_never_acks_or_leaves_old_state_usable(observed, tmp_path):
    worker, model, source = model_worker(tmp_path)
    with pytest.raises(RuntimeError, match="native loader failed"):
        with obs.observe_reload(worker, source, model):
            raise RuntimeError("native loader failed")
    with pytest.raises(ValueError, match="incomplete observed load"):
        obs.worker_state(worker)
    assert not any(r["event"] == "worker_load_completed" for r in obs.read_journals(observed))


def test_observation_failure_does_not_retain_stale_worker_state(observed, tmp_path):
    worker, model, source = model_worker(tmp_path)
    obs.worker_state(worker)
    with obs.observe_reload(worker, source / "missing", model):
        pass
    with pytest.raises(ValueError, match="incomplete observed load"):
        obs.worker_state(worker)


def test_real_serialized_batch_matches_request_and_consumed_updated_tokens(observed, tmp_path):
    worker, model, _ = model_worker(tmp_path)
    reload_broadcast(worker, model, 1)
    s = sample()
    record_request(worker, s)
    record_batch(3, [s])
    result = obs.verify(observed)
    assert result["samples_from_observed_trainer_reload"] == 1
    assert result["status"] == "observed_sampler_to_trainer_token_flow"
    assert result["completed_run"] is False
    assert result["optimizer_steps_verified"] is False
    assert result["joined_samples"][0]["step"] == 3


def rendered_two_turns():
    from renderers.default import DefaultRenderer
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from verifiers.v1 import Trace
    from verifiers.v1.clients.train import response_from_generate
    from verifiers.v1.graph import prepare_turn
    from verifiers.v1.types import UserMessage

    from prime_rl.orchestrator.trajectories import trace_to_samples

    vocab = {word: index for index, word in enumerate("[UNK] user assistant one answer done two again".split())}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['role'] + ' ' + message['content'] + ' ' }}{% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    renderer = DefaultRenderer(tokenizer)
    trace = Trace(task={"type": "Synthetic", "data": {"idx": 0, "prompt": []}})
    messages, requests = [], []
    for index, word in enumerate(["one", "two"]):
        messages.append(UserMessage(content=word))
        pending = prepare_turn(trace, messages)
        rendered = renderer.render([m.model_dump(exclude_none=True) for m in messages], add_generation_prompt=True)
        generated = [4, 5] if index == 0 else [7, 5]
        response = response_from_generate(
            {
                "prompt_ids": rendered.token_ids,
                "completion_ids": generated,
                "completion_logprobs": [-0.125, -0.25],
                "prompt_attribution": rendered,
                "content": "answer done" if index == 0 else "again done",
            },
            "synthetic",
        )
        pending.commit(response)
        messages.append(response.message)
        size = len(rendered.token_ids)
        requests.append(
            (
                TrainingSample(
                    token_ids=rendered.token_ids + generated,
                    mask=[False] * size + [True] * 2,
                    logprobs=[0.0] * size + [-0.125, -0.25],
                    temperatures=[1.0] * (size + 2),
                    env_name="synthetic",
                ),
                size,
            )
        )
    samples = trace_to_samples(trace, env_name="synthetic")
    assert len(samples) == 1 and trace.num_turns == 2
    samples[0].temperatures = [1.0] * len(samples[0].token_ids)
    samples[0].advantages = [1.0] * len(samples[0].token_ids)
    return samples[0], requests


@pytest.mark.parametrize(
    "case",
    [
        "whole",
        "completion_cut",
        "context_cut",
        "changed_generation",
        "bad_prompt",
        "bad_mask",
        "bad_logprob",
        "missing_preparation",
        "wrong_export",
    ],
)
def test_renderer_multi_turn_training_and_explicit_truncation(observed, tmp_path, monkeypatch, case):
    from prime_rl.trainer.batch import prepare_sample

    worker, model, _ = model_worker(tmp_path)
    reload_broadcast(worker, model, 1)
    s, requests = rendered_two_turns()
    for index, (request_sample, prompt_len) in enumerate(requests):
        if case == "changed_generation" and index == 1:
            reload_broadcast(worker, model, 2)
        record_request(worker, request_sample, identity=f"turn-{index}", prompt_len=prompt_len)
    if case == "bad_prompt":
        s.token_ids[5] += 100
    elif case == "bad_mask":
        s.mask[5] = True
    elif case == "bad_logprob":
        s.logprobs[-1] += 0.125
    limit = {"completion_cut": 9, "context_cut": 7, "missing_preparation": 9, "wrong_export": 9}.get(case, 10)
    if case == "missing_preparation":
        with monkeypatch.context() as disabled:
            disabled.delenv(obs.ENV)
            prepared = prepare_sample(s, limit)
    else:
        prepared = prepare_sample(s, limit)
    wire = msgspec.msgpack.encode(TrainingBatch(examples=[s], step=3))
    obs.observe_batch("batch_sent", wire, "run/rollouts/step_3/train_rollouts.bin")
    obs.observe_batch("batch_received", wire, "run/rollouts/step_3/train_rollouts.bin")
    if case == "wrong_export":
        prepared.input_ids[-1] += 100
    obs.observe_export(
        {
            "step": 3,
            "export_step": 3,
            "rank": 0,
            "micro_step": 0,
            "export_sequence_idx": 0,
            "run_id": "test-run",
            "token_ids": prepared.input_ids,
            "loss_mask": prepared.loss_mask,
            "inference_logprobs": prepared.inference_logprobs,
        }
    )
    if case.startswith("bad_") or case in {"missing_preparation", "wrong_export"}:
        with pytest.raises(ValueError, match="sampler evidence|exactly cover"):
            obs.verify(observed)
        return
    result = obs.verify(observed)
    assert result["samples_from_observed_trainer_reload"] == 1
    joined = result["joined_samples"][0]
    assert joined["request_ids"] == ["turn-0", "turn-1"]
    assert len(joined["sampling_spans"]) == 2
    assert joined["trainer_tokens"] == limit
    assert joined["trainer_supervised_tokens"] == sum(s.mask[:limit])
    assert joined["trainer_broadcast_steps"] == ([1, 2] if case == "changed_generation" else [1])


@pytest.mark.parametrize("truncated", [False, True])
def test_legacy_whole_sequence_journal_requires_exact_export(observed, tmp_path, monkeypatch, truncated):
    worker, model, _ = model_worker(tmp_path)
    reload_broadcast(worker, model, 1)
    s = sample()
    s.token_ids.append(4)
    s.mask.append(True)
    s.logprobs.append(-0.25)
    s.temperatures.append(1.0)
    record_request(worker, s)
    current_identity = obs.sample_identity

    def legacy_identity(*args):
        return {key: value for key, value in current_identity(*args).items() if key != "sampling_spans"}

    monkeypatch.setattr(obs, "sample_identity", legacy_identity)
    exported = copy.deepcopy(s)
    if truncated:
        for name in ("token_ids", "mask", "logprobs", "temperatures"):
            getattr(exported, name).pop()
    record_batch(3, [s], exported=[exported])
    if truncated:
        with pytest.raises(ValueError, match="exactly cover"):
            obs.verify(observed)
    else:
        joined = obs.verify(observed)["joined_samples"][0]
        assert joined["observed_trainer_reload"] and joined["sampling_spans"] is None


@pytest.mark.parametrize("ambiguous", [False, True])
def test_preparation_receipts_collapse_only_identical_payloads(observed, tmp_path, ambiguous):
    from prime_rl.trainer.batch import prepare_sample

    worker, model, _ = model_worker(tmp_path)
    reload_broadcast(worker, model, 1)
    s = sample()
    s.advantages = [1.0] * len(s.token_ids)
    record_request(worker, s)
    prepare_sample(s, 3)
    prepare_sample(s, 4 if ambiguous else 3)
    record_batch(3, [s])
    if ambiguous:
        with pytest.raises(ValueError, match="ambiguous observed trainer preparation"):
            obs.verify(observed)
    else:
        assert obs.verify(observed)["samples_from_observed_trainer_reload"] == 1


def test_multiple_updates_join_each_actual_wire_batch(observed, tmp_path):
    worker, model, _ = model_worker(tmp_path)
    for step in range(1, 4):
        if step > 1:
            reload_broadcast(worker, model, step - 1)
        s = sample()
        s.token_ids[-1] += step
        record_request(worker, s, identity=f"r{step}")
        record_batch(step, [s])
    result = obs.verify(observed)
    assert result["samples_from_observed_trainer_reload"] == 2
    assert [j["step"] for j in result["joined_samples"]] == [1, 2, 3]


def test_parameter_sampling_handles_noncontiguous_and_ignores_unobserved_change():
    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(torch.arange(100.0).reshape(10, 10).T))
    before = obs.parameter_sample(model)
    selected = {i * 99 // 16 for i in range(17)}
    index = next(i for i in range(100) if i not in selected)
    with torch.no_grad():
        model.weight[index // 10, index % 10] += 1
    assert obs.parameter_sample(model) == before


def test_optional_missing_worker_state_leaves_request_unobserved(observed, monkeypatch):
    class Engine:
        async def collective_rpc(self, method):
            return [None]

    request = SimpleNamespace(stream=False, features=None, token_ids=[1], cache_salt="0")
    assert asyncio.run(obs.request_started(Engine(), request, "r")) is None
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")
    with pytest.raises(obs.ObservationError, match="missing worker"):
        asyncio.run(obs.request_started(Engine(), request, "r"))


def test_initial_policy_consumption_is_inconclusive(observed, tmp_path):
    worker, _, _ = model_worker(tmp_path)
    s = sample()
    record_request(worker, s)
    record_batch(1, [s])
    assert obs.verify(observed)["status"] == "inconclusive_no_observed_trainer_reload"


@pytest.mark.parametrize("mismatch", ["checkpoint", "generation"])
def test_stable_mixed_tp_worker_states_are_rejected(observed, tmp_path, mismatch):
    worker, model, source = model_worker(tmp_path)
    second_dir = tmp_path / "second"
    second_dir.mkdir()
    other, other_model, other_source = model_worker(second_dir)
    other.rank = 1
    worker.vllm_config.parallel_config.tensor_parallel_size = 2
    other.vllm_config.parallel_config.tensor_parallel_size = 2
    if mismatch == "checkpoint":
        from safetensors.torch import save_file

        save_file({"weight": torch.ones(2, 3) * 2}, str(other_source / "model.safetensors"))
    with obs.observe_reload(worker, source, model):
        with torch.no_grad():
            model.weight.add_(1)
    for _ in range(2 if mismatch == "generation" else 1):
        with obs.observe_reload(other, other_source, other_model):
            with torch.no_grad():
                other_model.weight.add_(1)
    workers = [obs.worker_state(worker), obs.worker_state(other)]
    start = obs.emit("request_started", request_id="mixed", workers=workers, tensor_parallel_size=2)
    s = sample()
    obs.emit(
        "request_completed",
        request_id="mixed",
        start_receipt=start,
        workers=workers,
        stable_worker_generations=True,
        samples=[obs.sample_identity(s.token_ids, s.mask, s.logprobs)],
    )
    record_batch(1, [s])
    with pytest.raises(ValueError, match="mixed checkpoint"):
        obs.verify(observed)


@pytest.mark.parametrize("mismatch", ["run_directory", "run_id"])
def test_multiple_training_runs_are_explicitly_rejected(observed, tmp_path, mismatch):
    worker, _, _ = model_worker(tmp_path)
    s = sample()
    record_request(worker, s)
    record_batch(1, [s])
    rows = obs.read_journals(observed)
    if mismatch == "run_directory":
        original = next(r["payload"] for r in rows if r["event"] == "batch_sent")
        payload = {**original, "path": "other/path", "run_directory": "other/run", "step": 2}
        for event in ["batch_sent", "batch_received"]:
            obs.emit(event, **payload)
    else:
        payload = next(r["payload"] for r in rows if r["event"] == "trainer_tokens")
        obs.emit("trainer_tokens", **{**payload, "run_id": "other"})
    with pytest.raises(ValueError, match="exactly one training run"):
        obs.verify(observed)


@pytest.mark.parametrize("kind", ["missing_request", "changed_generation", "ambiguous_generation", "missing_trainer"])
def test_incomplete_or_ambiguous_evidence_never_passes(observed, tmp_path, kind):
    worker, model, source = model_worker(tmp_path)
    s = sample()
    if kind != "missing_request":
        record_request(worker, s, change_during_request=kind == "changed_generation")
    if kind == "ambiguous_generation":
        with obs.observe_reload(worker, source, model):
            with torch.no_grad():
                model.weight.add_(1)
        record_request(worker, s, identity="r2")
    if kind == "missing_trainer":
        wire = msgspec.msgpack.encode(TrainingBatch(examples=[s], step=1))
        for event in ["batch_sent", "batch_received"]:
            obs.observe_batch(event, wire, "path")
    else:
        record_batch(1, [s])
    with pytest.raises(ValueError):
        obs.verify(observed)


def test_real_serialized_batch_payload_drift_is_detected(observed, tmp_path):
    worker, _, _ = model_worker(tmp_path)
    s = sample()
    record_request(worker, s)
    wire = msgspec.msgpack.encode(TrainingBatch(examples=[s], step=1))
    obs.observe_batch("batch_sent", wire, "path")
    s.logprobs[2] = -0.25
    wire = msgspec.msgpack.encode(TrainingBatch(examples=[s], step=1))
    obs.observe_batch("batch_received", wire, "path")
    with pytest.raises(ValueError, match="batches differ"):
        obs.verify(observed)


def test_fp32_logprob_identity_preserves_mask_and_token_identity():
    a = obs.sample_identity([1, 2], [False, True], [999, -0.1])
    b = obs.sample_identity([1, 2], [False, True], [0, float(torch.tensor(-0.1))])
    assert a == b
    assert a != obs.sample_identity([1, 3], [False, True], [0, -0.1])
    with pytest.raises(ValueError, match="nonfinite"):
        obs.sample_identity([1], [True], [float("nan")])


def test_bool_and_integer_masks_have_identical_identity():
    assert obs.sample_identity([1, 2], [False, True], [0, -0.1]) == obs.sample_identity([1, 2], [0, 1], [0, -0.1])
    with pytest.raises(ValueError, match="0/1 masks"):
        obs.sample_identity([1, 2], [0, 2], [0, -0.1])


def test_all_false_mask_is_recorded_but_unsupported_for_verification(observed, monkeypatch):
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")
    s = sample()
    s.mask = [False] * len(s.token_ids)
    wire = msgspec.msgpack.encode(TrainingBatch(examples=[s], step=1))
    for event in ["batch_sent", "batch_received"]:
        obs.observe_batch(event, wire, "run/rollouts/step_1/train_rollouts.bin")
    assert len(obs.read_journals(observed)) == 2
    with pytest.raises(ValueError, match="unsupported shipped sample: no supervised tokens"):
        obs.verify(observed)


def test_relative_absolute_and_symlink_paths_normalize_to_one_batch(observed, tmp_path):
    worker, _, _ = model_worker(tmp_path)
    s = sample()
    record_request(worker, s)
    record_batch(1, [s])
    sent = next(r["payload"] for r in obs.read_journals(observed) if r["event"] == "batch_sent")
    assert sent["path"] == str(tmp_path / "run/rollouts/step_1/train_rollouts.bin")
    Path("alias").symlink_to(tmp_path / "run", target_is_directory=True)
    wire = msgspec.msgpack.encode(TrainingBatch(examples=[s], step=2))
    obs.observe_batch("path_probe", wire, "alias/rollouts/step_2/train_rollouts.bin")
    assert obs.read_journals(observed)[-1]["payload"]["path"] == str(
        tmp_path / "run/rollouts/step_2/train_rollouts.bin"
    )


def test_duplicate_completion_cannot_justify_duplicate_shipped_samples(observed, tmp_path):
    worker, _, _ = model_worker(tmp_path)
    s = sample()
    record_request(worker, s)
    completion = next(r for r in obs.read_journals(observed) if r["event"] == "request_completed")
    obs.emit("request_completed", **completion["payload"])
    record_batch(1, [s, s])
    with pytest.raises(ValueError, match="duplicate request completion"):
        obs.verify(observed)


def test_duplicate_request_identity_is_rejected(observed, tmp_path):
    worker, _, _ = model_worker(tmp_path)
    record_request(worker, sample())
    record_request(worker, sample())
    record_batch(1, [sample(), sample()])
    with pytest.raises(ValueError, match="duplicate observed request identity"):
        obs.verify(observed)


def test_lora_request_is_unobserved_or_required_error(observed, monkeypatch):
    request = SimpleNamespace(stream=False, features=None)
    assert asyncio.run(obs.request_started(None, request, "r", lora_request=object())) is None
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")
    with pytest.raises(obs.ObservationError, match="LoRA"):
        asyncio.run(obs.request_started(None, request, "r", lora_request=object()))


@pytest.mark.parametrize(
    "unsupported",
    ["data_parallel_size", "pipeline_parallel_size", "lora_config", "speculative_config", "kv_transfer_config"],
)
def test_unsupported_worker_scope_is_explicitly_rejected(observed, tmp_path, unsupported):
    worker, _, _ = model_worker(tmp_path)
    config = worker.vllm_config
    if unsupported.endswith("_size"):
        setattr(config.parallel_config, unsupported, 2)
    else:
        setattr(config, unsupported, object())
    with pytest.raises(ValueError, match="observation"):
        obs.worker_state(worker)


def test_changed_foreign_checkpoint_does_not_claim_trainer_reload(observed, tmp_path):
    worker, model, source = model_worker(tmp_path)
    with obs.observe_reload(worker, source, model):
        with torch.no_grad():
            model.weight.add_(1)
    record_request(worker, sample())
    record_batch(1, [sample()])
    result = obs.verify(observed)
    assert result["samples_from_observed_trainer_reload"] == 0
    assert result["joined_samples"][0]["sampled_parameter_change_observed"] is True


@pytest.mark.parametrize("mismatch", ["content", "path", "run_id", "run_directory", "duplicate"])
def test_broadcast_source_binding_rejects_wrong_or_ambiguous_evidence(observed, tmp_path, mismatch):
    import shutil

    worker, model, source = model_worker(tmp_path)
    broadcast = Path("run/broadcasts/step_1")
    shutil.copytree(source, broadcast)
    source = broadcast.resolve()
    with obs.observe_reload(worker, source, model):
        with torch.no_grad():
            model.weight.add_(1)
    manifest = obs.checkpoint_manifest(source)
    manifest["directory"] = str(Path("run/broadcasts/step_1").resolve())
    if mismatch == "content":
        manifest["content_sha256"] = "other-content"
    elif mismatch == "path":
        manifest["directory"] = str(tmp_path / "foreign")
    payload = dict(checkpoint=manifest, run_directory=str(Path("run").resolve()), step=1, run_id="test-run")
    if mismatch in ("run_id", "run_directory"):
        payload[mismatch] = "other"
    obs.emit("trainer_broadcast", **payload)
    if mismatch == "duplicate":
        obs.emit("trainer_broadcast", **payload)
    record_request(worker, sample())
    record_batch(2, [sample()])
    if mismatch == "content":
        assert obs.verify(observed)["samples_from_observed_trainer_reload"] == 0
    else:
        with pytest.raises(ValueError):
            obs.verify(observed)


def test_duplicate_trainer_export_cannot_replace_missing_sequence(observed, tmp_path):
    worker, _, _ = model_worker(tmp_path)
    s = sample()
    record_request(worker, s, identity="r1")
    record_request(worker, s, identity="r2")
    record_batch(1, [s])
    original = next(r["payload"] for r in obs.read_journals(observed) if r["event"] == "trainer_tokens")
    obs.emit("trainer_tokens", **original)
    with pytest.raises(ValueError, match="duplicate trainer token export"):
        obs.verify(observed)


def test_missing_tp_rank_cannot_look_like_complete_request(observed, tmp_path):
    worker, _, _ = model_worker(tmp_path)
    worker.vllm_config.parallel_config.tensor_parallel_size = 2
    workers = [obs.worker_state(worker)]
    start = obs.emit("request_started", request_id="missing-rank", workers=workers, tensor_parallel_size=2)
    s = sample()
    obs.emit(
        "request_completed",
        request_id="missing-rank",
        start_receipt=start,
        workers=workers,
        stable_worker_generations=True,
        samples=[obs.sample_identity(s.token_ids, s.mask, s.logprobs)],
    )
    record_batch(1, [s])
    with pytest.raises(ValueError, match="cover configured TP size"):
        obs.verify(observed)


def test_mixed_launches_in_reused_directory_are_rejected(observed, monkeypatch):
    obs.emit("first-run")
    monkeypatch.setenv(obs.ID_ENV, str(uuid.uuid4()))
    obs.emit("second-run")
    with pytest.raises(ValueError, match="multiple launch identities"):
        obs.read_journals(observed)


def test_previous_run_cannot_verify_as_new_or_unspecified_run(observed, monkeypatch):
    obs.emit("old-run")
    with pytest.raises(ValueError, match="launch identity"):
        obs.verify(observed, str(uuid.uuid4()))
    monkeypatch.delenv(obs.ID_ENV)
    with pytest.raises(ValueError, match="launch identity"):
        obs.verify(observed)


@pytest.mark.parametrize(
    "defect",
    [
        None,
        "missing_initial",
        "cache_false",
        "wrong_owner",
        "missing_completion",
        "unstable",
        "missing_mode",
        "wrong_worker_binding",
        "reload_gap",
        "orphan_completion",
        "failed_load",
        "orphan_start",
        "missing_closure",
        "duplicate_closure",
        "wrong_close_generation",
        "wrong_close_predecessor",
        "late_request",
        "missing_close_ack",
        "duplicate_close_ack",
        "wrong_ack_receipt",
        "wrong_ack_id",
        "self_ack",
        "wrong_close_pid",
    ],
)
def test_strict_observer_requires_closed_acknowledged_engine_chain(observed, tmp_path, monkeypatch, defect):
    monkeypatch.setenv("PRIME_RL_OBSERVATION_REQUIRED", "1")
    worker, model, _ = model_worker(tmp_path)
    engine = str(uuid.uuid4())
    initial = copy.deepcopy(obs.worker_state(worker))

    def physical(state, reload_id):
        return {
            "rank": state["rank"],
            "tensor_parallel_size": 1,
            "generation": state["generation"],
            "checkpoint_sha256": state["checkpoint"]["content_sha256"],
            "weight_dir": state["checkpoint"]["directory"],
            "reload_id": reload_id,
            "complete": True,
            "owner": engine,
        }

    bound = physical(initial, None)
    if defect == "wrong_owner":
        bound["owner"] = str(uuid.uuid4())
    observed_initial = copy.deepcopy(initial)
    if defect == "wrong_worker_binding":
        observed_initial["receipt"] = "unknown"
    previous = "missing"
    if defect != "missing_initial":
        previous = obs.emit(
            "request_consistency_initialized",
            engine_id=engine,
            weight_update_consistency="request_drain",
            workers=[bound],
            observed_workers=[observed_initial],
        )
    reload_broadcast(worker, model, 1)
    loaded = copy.deepcopy(obs.worker_state(worker))
    reload_receipt = obs.emit(
        "request_consistent_reload_completed",
        engine_id=engine,
        weight_update_consistency="request_drain",
        previous_reload_receipt=previous,
        generation=2 if defect == "reload_gap" else 1,
        cache_reset=defect != "cache_false",
        workers=[physical(loaded, "load1")],
        observed_workers=[loaded],
        request={
            "reload_id": "load1",
            "expected_generation": 0,
            "step": 1,
            "weight_dir": loaded["checkpoint"]["directory"],
            "checkpoint_sha256": loaded["checkpoint"]["content_sha256"],
        },
    )
    consistency = {
        "weight_update_consistency": "request_drain",
        "consistency_generation": 1,
        "consistency_engine_id": engine,
    }
    s = sample()
    record_request(worker, s, consistency=None if defect == "missing_mode" else consistency)
    record_batch(1, [s])
    if defect in {"missing_completion", "unstable"}:
        start = obs.emit(
            "request_started", request_id="unshipped", workers=[loaded], tensor_parallel_size=1, **consistency
        )
        if defect == "unstable":
            obs.emit(
                "request_completed",
                request_id="unshipped",
                start_receipt=start,
                workers=[loaded],
                samples=[],
                stable_worker_generations=False,
                **consistency,
            )
    if defect == "orphan_completion":
        reload_broadcast(worker, model, 2)
    if defect == "failed_load":
        obs.emit("worker_load_failed", rank=0, nonce="failed", error="partial_load")
    if defect == "orphan_start":
        obs.emit("worker_load_started", rank=0, nonce="incomplete", previous=loaded, checkpoint=loaded["checkpoint"])
    if defect != "missing_closure":
        for _ in range(2 if defect == "duplicate_closure" else 1):
            close_id = str(uuid.uuid4())
            pid = obs.os.getpid()
            with monkeypatch.context() as closure_process:
                if defect == "wrong_close_pid":
                    closure_process.setattr(obs.os, "getpid", lambda: pid + 2)
                closure_receipt = obs.emit(
                    "request_consistency_closed",
                    _durable=True,
                    engine_id=engine,
                    close_id=close_id,
                    generation=2 if defect == "wrong_close_generation" else 1,
                    previous_reload_receipt="unknown" if defect == "wrong_close_predecessor" else reload_receipt,
                    weight_update_consistency="request_drain",
                )
            if defect != "missing_close_ack":
                with monkeypatch.context() as orchestrator_process:
                    if defect != "self_ack":
                        orchestrator_process.setattr(obs.os, "getpid", lambda: pid + 1)
                    for _ in range(2 if defect == "duplicate_close_ack" else 1):
                        obs.emit(
                            "request_consistency_close_acknowledged",
                            _durable=True,
                            engine_id=engine,
                            close_id=str(uuid.uuid4()) if defect == "wrong_ack_id" else close_id,
                            generation=1,
                            closure_receipt="wrong" if defect == "wrong_ack_receipt" else closure_receipt,
                        )
    if defect == "late_request":
        record_request(worker, sample(), consistency=consistency)
    if defect is None:
        result = obs.verify(observed)
        assert result["samples_from_observed_trainer_reload"] == 1
        assert result["weight_update_consistency"] == "request_drain"
        assert result["request_consistency"]["engine_id"] == engine
        assert result["request_consistency"]["initial_receipt"] == previous
        assert result["request_consistency"]["reload_receipts"] == [reload_receipt]
        assert result["completed_run"] is False and result["optimizer_steps_verified"] is False
    else:
        with pytest.raises(ValueError):
            obs.verify(observed)


def test_live_journal_reads_ignore_only_incomplete_owned_tails(observed):
    import os
    import socket

    receipt = obs.emit("live-fixture", value=1)
    path = next(observed.glob("*.jsonl"))
    owners = {(socket.gethostname(), os.getpid())}
    with path.open("ab") as stream:
        stream.write(b'{"unfinished":')
    assert obs.read_journals(observed, process_owners=owners, allow_incomplete=True)[0]["receipt"] == receipt
    assert obs.read_journals(observed, process_owners={("unowned", 123)}, allow_incomplete=True) == []
    with path.open("ab") as stream:
        stream.write(b"broken}\n")
    assert obs.read_journals(observed, process_owners=owners, allow_incomplete=True)[0]["receipt"] == receipt
    with pytest.raises(ValueError):
        obs.read_journals(observed)


@pytest.mark.parametrize("fault", [None, "parent", "checkpoint", "terminal", "foreign"])
def test_static_replicas_require_common_observed_checkpoint_schedule(fault):
    def group():
        return [
            {
                "event": "request_consistency_initialized",
                "payload": {"workers": [{"rank": 0, "weight_dir": "/parent", "checkpoint_sha256": "parent"}]},
            },
            {
                "event": "request_consistent_reload_completed",
                "payload": {
                    "generation": 1,
                    "request": {"weight_dir": "/run/broadcasts/step_1", "checkpoint_sha256": "updated", "step": 1},
                },
            },
            {"event": "request_consistency_closed", "payload": {"generation": 1}},
        ]

    groups = {"a": group(), "b": group()}
    broadcasts = [
        {
            "event": "trainer_broadcast",
            "payload": {"step": 1, "checkpoint": {"directory": "/run/broadcasts/step_1", "content_sha256": "updated"}},
        }
    ]
    if fault == "parent":
        groups["b"][0]["payload"]["workers"][0]["checkpoint_sha256"] = "foreign"
    elif fault == "checkpoint":
        groups["b"][1]["payload"]["request"]["checkpoint_sha256"] = "foreign"
    elif fault == "terminal":
        groups["b"][2]["payload"]["generation"] = 0
    elif fault == "foreign":
        broadcasts = []
    if fault:
        with pytest.raises(ValueError, match="replicas disagree|observed trainer broadcast"):
            obs.verify_replica_checkpoints(groups, broadcasts, observation_id=str(uuid.uuid4()))
    else:
        obs.verify_replica_checkpoints(groups, broadcasts, observation_id=str(uuid.uuid4()))
