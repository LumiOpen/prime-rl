import copy
import hashlib
import json
import runpy
import sys
import tomllib

import pytest
import tomli_w

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.configs.trainer import TrainerConfig
from prime_rl.utils.prepare_components import bind, prepare, resolve


@pytest.fixture
def templates(tmp_path):
    trainer = {
        "max_steps": 4,
        "model": {"name": "${POLICY}", "seq_len": 64, "impl": "hf", "attn": "flash_attention_2"},
        "weight_broadcast": {"type": "nccl", "inference_world_size": 2},
        "ckpt": {"resume_step": -1},
    }
    orchestrator = {
        "max_steps": 4,
        "model": {"name": "${POLICY}"},
        "seq_len": 64,
        "batch_size": 8,
        "group_size": 2,
        "renderer": {"name": "default"},
        "train": {"env": [{"id": "reverse-text", "name": "toy"}]},
        "weight_broadcast": {"type": "nccl", "inference_world_size": 2},
        "ckpt": {"resume_step": -1},
    }
    paths = [tmp_path / name for name in ("train.toml", "orch.toml", "bindings.json")]
    paths[0].write_text(tomli_w.dumps(trainer))
    paths[1].write_text(tomli_w.dumps(orchestrator))
    paths[2].write_text(json.dumps({"POLICY": '/models/weights "quoted" $(never_execute)'}))
    return paths


def test_prepare_retains_authoring_effective_settings_and_does_not_launch(templates, tmp_path):
    sentinel = tmp_path / "prior-run"
    sentinel.write_text("retained")
    output = tmp_path / "new" / "prepared"
    report = prepare(*templates, output)
    assert report["scope"] == "configuration_only"
    assert report["pending"] and not (output / "run").exists()
    assert report == json.loads((output / "handoff.json").read_text())
    assert sentinel.read_text() == "retained"
    assert output.stat().st_mode & 0o777 == 0o700
    for name, digest in report["files"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
    for component, cls in (("trainer", TrainerConfig), ("orchestrator", OrchestratorConfig)):
        authored = tomllib.loads((output / f"{component}.toml").read_text())
        effective = tomllib.loads((output / f"{component}.effective.toml").read_text())
        assert cls.model_validate(authored).model_dump() == cls.model_validate(effective).model_dump()
        assert authored["model"]["name"] == '/models/weights "quoted" $(never_execute)'
        assert effective["weight_broadcast"]["type"] == "nccl"
        assert effective["weight_broadcast"]["inference_world_size"] == 2
        assert effective["ckpt"]["resume_step"] == -1
        expected = output / "run" if component == "trainer" else output / "run" / "run_default"
        assert authored["output_dir"] == str(expected)
    with pytest.raises(FileExistsError, match="must be new"):
        prepare(*templates, output)


@pytest.mark.parametrize("target", ["exists", "dangling"])
def test_refuse_symlink_output(templates, tmp_path, target):
    output = tmp_path / "out"
    output.symlink_to(tmp_path if target == "exists" else tmp_path / "absent", target_is_directory=True)
    with pytest.raises(FileExistsError):
        prepare(*templates, output)


@pytest.mark.parametrize("value", [None, "", "  ", "${NEXT}"])
def test_unresolved_binding(value):
    with pytest.raises(ValueError, match="Missing or unresolved binding: PATH"):
        bind({"path": "${PATH}"}, {"PATH": value})


def test_recursive_binding_preserves_native_values_and_rejects_interpolation():
    document = {"array": [True, 4, 0.1, "None", "literal", "${PATH}"], "table": {"path": "${PATH}"}}
    before = copy.deepcopy(document)
    bound, names = bind(document, {"PATH": 'a\nquote"'})
    assert document == before and names == {"PATH"}
    assert bound["array"] == [True, 4, 0.1, "None", "literal", 'a\nquote"']
    with pytest.raises(ValueError, match="complete string"):
        bind({"path": "prefix/${PATH}"}, {"PATH": "value"})


@pytest.mark.parametrize("values", [[], {"POLICY": 3}, {"POLICY": "model", "TYPO": "x"}, {}])
def test_bad_bindings_fail_before_output(templates, tmp_path, values):
    templates[2].write_text(json.dumps(values))
    with pytest.raises(ValueError):
        prepare(*templates, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "side,field,value",
    [
        (side, field, value)
        for side in (0, 1)
        for field, value in [
            ("output_dir", "/old"),
            ("max_steps", 3),
            ("seq_len", 128),
            ("model", "other"),
            ("type", "filesystem"),
            ("port", 12345),
            ("timeout", 12345),
            ("inference_world_size", 3),
            ("quantize_in_weight_transfer", True),
            ("resume_step", 20),
        ]
    ]
    + [(0, "checkpoint_output", "/old-checkpoints")],
)
def test_component_disagreement_or_old_state_rejected(templates, tmp_path, side, field, value):
    document = tomllib.loads(templates[side].read_text())
    if field in ("type", "port", "timeout", "inference_world_size", "quantize_in_weight_transfer"):
        if field == "type":
            document["weight_broadcast"] = {"type": value}
        else:
            document["weight_broadcast"][field] = value
    elif field in ("resume_step", "checkpoint_output"):
        document["ckpt"]["resume_step" if field == "resume_step" else "output_dir"] = value
    elif field == "seq_len":
        (document["model"] if side == 0 else document)[field] = value
    elif field == "model":
        document["model"]["name"] = value
    else:
        document[field] = value
    templates[side].write_text(tomli_w.dumps(document))
    with pytest.raises(ValueError, match="Component mismatch|fresh preparation|full-state resume|external checkpoint"):
        prepare(*templates, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_filesystem_and_no_checkpoint_configs(templates, tmp_path):
    docs = []
    for path in templates[:2]:
        doc, _ = bind(tomllib.loads(path.read_text()), {"POLICY": "model"})
        doc.pop("ckpt")
        doc["weight_broadcast"] = {"type": "filesystem"}
        docs.append(doc)
    resolved = resolve(*docs, tmp_path / "run")
    assert all(doc["weight_broadcast"]["type"] == "filesystem" for doc in resolved)


def test_cli_prepares_native_configs(templates, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_components",
            "--trainer",
            str(templates[0]),
            "--orchestrator",
            str(templates[1]),
            "--bindings",
            str(templates[2]),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    monkeypatch.delitem(sys.modules, "prime_rl.utils.prepare_components")
    runpy.run_module("prime_rl.utils.prepare_components", run_name="__main__")
    assert json.loads(capsys.readouterr().out)["status"] == "native_component_configs_validated"


def test_duplicate_binding_and_placeholder_key_rejected(templates, tmp_path):
    templates[2].write_text('{"POLICY": "first", "POLICY": "second"}')
    with pytest.raises(ValueError, match="Duplicate binding"):
        prepare(*templates, tmp_path / "out")
    with pytest.raises(ValueError, match="not TOML keys"):
        bind({"${KEY}": "value"}, {})


@pytest.mark.parametrize("explicit", [False, True])
def test_unbounded_horizon_stays_unbounded_in_report(templates, tmp_path, explicit):
    for path in templates[:2]:
        document = tomllib.loads(path.read_text())
        document.pop("max_steps")
        if explicit:
            document["max_steps"] = "None"
        path.write_text(tomli_w.dumps(document))
    assert prepare(*templates, tmp_path / "out")["max_steps"] is None


@pytest.mark.parametrize("side", [0, 1])
def test_native_wandb_pairing_applies(templates, tmp_path, side):
    document = tomllib.loads(templates[side].read_text())
    document["wandb"] = {"project": "experiment"}
    templates[side].write_text(tomli_w.dumps(document))
    with pytest.raises(ValueError, match="W&B"):
        prepare(*templates, tmp_path / "out")


@pytest.mark.parametrize(
    "side,change",
    [(0, "remove_ckpt"), (1, "remove_ckpt"), (0, "interval"), (1, "resume"), (0, "tokenizer"), (1, "tokenizer")],
)
def test_native_shared_validators_apply(templates, tmp_path, side, change):
    document = tomllib.loads(templates[side].read_text())
    if change == "remove_ckpt":
        document.pop("ckpt")
    elif change == "interval":
        document["ckpt"]["interval"] = 11
    elif change == "resume":
        document["ckpt"]["resume_step"] = "None"
    else:
        document["tokenizer"] = {"chat_template": "some-template"}
    templates[side].write_text(tomli_w.dumps(document))
    with pytest.raises(ValueError, match="checkpoint|chat_template"):
        prepare(*templates, tmp_path / "out")


def test_native_serialization_drift_rejected(templates, tmp_path, monkeypatch):
    import prime_rl.utils.prepare_components as module

    original = module.to_toml_dict

    def broken(config):
        return {**original(config), "max_steps": 99}

    monkeypatch.setattr(module, "to_toml_dict", broken)
    with pytest.raises(ValueError, match="changed on TOML reload"):
        prepare(*templates, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_cli_input_error_has_no_traceback(templates, tmp_path, monkeypatch, capsys):
    from prime_rl.utils.prepare_components import main

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_components",
            "--trainer",
            str(templates[0]),
            "--orchestrator",
            str(templates[1]),
            "--bindings",
            str(tmp_path / "missing"),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert "missing" in stderr and "Traceback" not in stderr
