import copy
import hashlib
import json
import runpy
import sys
import tomllib

import pytest
import tomli_w

from prime_rl.configs.rl import RLConfig
from prime_rl.utils.prepare_rl import merge_site, prepare, resolve


@pytest.fixture
def documents():
    science = {
        'model': {'name': '${POLICY}'}, 'max_steps': 2, 'seq_len': 128,
        'weight_broadcast': {'type': 'filesystem'},
        'trainer': {'model': {'impl': 'hf', 'attn': 'flash_attention_2'}, 'optim': {'lr': 4e-7}},
        'orchestrator': {'batch_size': 8, 'group_size': 2, 'renderer': {'name': 'default'},
                         'train': {'env': [{'id': 'reverse-text'}]}},
        'inference': {'enable_fp32_lm_head': False},
    }
    site = {'deployment': {'type': 'single_node', 'num_train_gpus': 4, 'num_infer_gpus': 4},
            'inference': {'parallel': {'tp': 4, 'dp': 1}, 'server': {'host': '127.0.0.1', 'port': 8765}},
            'trainer': {'env_vars': {'HIP_VISIBLE_DEVICES': '0,1,2,3'}}}
    return science, site


@pytest.fixture
def inputs(tmp_path, documents):
    science, site = documents
    paths = [tmp_path / name for name in ('science.toml', 'bindings.json', 'site.toml')]
    paths[0].write_text(tomli_w.dumps(science))
    paths[1].write_text(json.dumps({'POLICY': '/model/quote" $(never execute)'}))
    paths[2].write_text(tomli_w.dumps(site))
    return paths


def test_native_combined_preparation_and_roundtrip(inputs, tmp_path):
    output = tmp_path / 'prepared'
    result = prepare(*inputs, output)
    assert result['scope'] == 'configuration_only'
    assert not (output / 'run').exists()
    assert output.stat().st_mode & 0o777 == 0o700
    for name, sha in result['files'].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == sha
    assert json.loads((output / 'handoff.json').read_text()) == result
    config = RLConfig.model_validate(tomllib.loads((output / 'rl.toml').read_text()))
    effective = RLConfig.model_validate(tomllib.loads((output / 'rl.effective.toml').read_text()))
    assert config.model_dump() == effective.model_dump()
    assert config.trainer.optim.lr == 4e-7
    assert config.inference.enable_fp32_lm_head is False
    assert config.inference.parallel.tp == 4
    assert config.orchestrator.num_train_workers == 4
    assert config.trainer.weight_broadcast.type == config.orchestrator.weight_broadcast.type == 'filesystem'
    assert str(config.trainer.output_dir) == str(output / 'run')
    assert str(config.orchestrator.output_dir) == str(output / 'run/run_default')
    assert config.model.name == '/model/quote" $(never execute)'
    with pytest.raises(FileExistsError):
        prepare(*inputs, output)


@pytest.mark.parametrize('change', ['transport', 'dp', 'workers'])
def test_rejects_actual_native_silent_rewrites(documents, tmp_path, change):
    science, site = documents
    science['model']['name'] = 'local'
    if change == 'transport':
        science['trainer']['weight_broadcast'] = {'type': 'nccl'}
    elif change == 'dp':
        site['inference']['parallel']['dp'] = 2
    else:
        science['orchestrator']['num_train_workers'] = 1
    before = copy.deepcopy((science, site))
    with pytest.raises(ValueError, match='rewrites'):
        resolve(merge_site(science, site), tmp_path / 'run')
    assert (science, site) == before


@pytest.mark.parametrize('site', [{'trainer': {'optim': {'lr': .01}}}, {'inference': {'enable_fp32_lm_head': True}}, {'unknown': {}}])
def test_site_cannot_change_science(documents, site):
    with pytest.raises(ValueError, match='Not a site field'):
        merge_site(documents[0], site)


def test_site_duplicate_is_not_an_override(documents):
    science, site = documents
    science['deployment'] = site['deployment']
    with pytest.raises(ValueError, match='one place'):
        merge_site(science, site)


@pytest.mark.parametrize('field', ['output_dir', 'trainer.output_dir', 'trainer.ckpt.resume_step', 'ckpt.resume_step', 'inference.output_dir'])
def test_fresh_run_refuses_external_state(documents, tmp_path, field):
    science, site = documents
    target = science
    parts = field.split('.')
    for key in parts[:-1]:
        target = target.setdefault(key, {})
    target[parts[-1]] = -1 if parts[-1] == 'resume_step' else '/old'
    with pytest.raises(ValueError, match='fresh run'):
        resolve(merge_site(science, site), tmp_path / 'run')


def test_clean_outputs_refused(documents, tmp_path):
    science, site = documents
    science['clean_output_dir'] = True
    with pytest.raises(ValueError, match='never cleans'):
        resolve(merge_site(science, site), tmp_path / 'run')


@pytest.mark.parametrize('bindings', ['[]', '{"POLICY": 3}', '{}', '{"POLICY":"a","EXTRA":"b"}', '{"POLICY":"a","POLICY":"b"}'])
def test_bad_bindings_leave_no_outputs(inputs, tmp_path, bindings):
    inputs[1].write_text(bindings)
    with pytest.raises(ValueError):
        prepare(*inputs, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_output_symlink_refused(inputs, tmp_path):
    out = tmp_path / 'out'
    out.symlink_to(tmp_path / 'missing')
    with pytest.raises(FileExistsError):
        prepare(*inputs, out)


def test_cli_native_preparation(inputs, tmp_path, monkeypatch, capsys):
    argv = ['prepare_rl', '--config', str(inputs[0]), '--bindings', str(inputs[1]),
            '--site', str(inputs[2]), '--output', str(tmp_path / 'out')]
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.delitem(sys.modules, 'prime_rl.utils.prepare_rl')
    runpy.run_module('prime_rl.utils.prepare_rl', run_name='__main__')
    assert json.loads(capsys.readouterr().out)['scope'] == 'configuration_only'
    with pytest.raises(SystemExit) as error:
        runpy.run_module('prime_rl.utils.prepare_rl', run_name='__main__')
    assert error.value.code == 2
    assert 'Traceback' not in capsys.readouterr().err


def test_explicit_empty_tables_get_native_defaults(documents, tmp_path):
    science, site = documents
    science['model']['name'] = 'local'
    science['trainer']['model']['compile'] = 'None'
    science['trainer']['data'] = {}
    submitted, effective = resolve(merge_site(science, site), tmp_path / 'run')
    assert submitted['trainer']['data'] == {}
    assert effective['trainer']['data']['replay'] is False
    assert effective['trainer']['model']['compile'] == 'None'


@pytest.mark.parametrize("fault", ["removed", "reload"])
def test_native_serialization_changes_rejected(documents, tmp_path, monkeypatch, fault):
    import prime_rl.utils.prepare_rl as module
    science, site = documents
    science['model']['name'] = 'local'
    original = module.to_toml_dict
    def changed(config):
        result = original(config)
        if fault == 'removed':
            del result['trainer']['optim']['lr']
        else:
            result['trainer']['optim']['weight_decay'] = .345
        return result
    monkeypatch.setattr(module, 'to_toml_dict', changed)
    with pytest.raises(ValueError, match='removed explicit|changed on TOML reload'):
        module.resolve(merge_site(science, site), tmp_path / 'run')


@pytest.mark.parametrize("science", [{}, {"inference": "None"}])
def test_site_cannot_enable_managed_inference(science):
    with pytest.raises(ValueError, match="Declare an inference table"):
        merge_site(science, {"inference": {"parallel": {"tp": 1}}})


def test_omitted_deployment_and_broadcast_use_native_defaults(documents, tmp_path):
    science, _ = documents
    science['model']['name'] = 'local'
    science.pop('weight_broadcast')
    _, effective = resolve(merge_site(science, {}), tmp_path / 'run')
    assert effective['deployment']['num_train_gpus'] == 1
    assert effective['weight_broadcast']['type'] == 'nccl'
