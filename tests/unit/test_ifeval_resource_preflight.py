import json

import nltk
import pytest
from dolci_ifeval_env import env, env_fi, mt_env, mt_env_fi
from ifeval_env.IFEvalG import instructions_util
from nltk.tokenize.punkt import PunktParameters, save_punkt_params

LOADERS = [env.load_environment, env_fi.load_environment, mt_env.load_environment, mt_env_fi.load_environment]


@pytest.fixture
def tokenizer_path(tmp_path, monkeypatch):
    monkeypatch.setattr(nltk.data, "path", [str(tmp_path)])
    nltk.data.clear_cache()
    nltk.tokenize._get_punkt_tokenizer.cache_clear()
    instructions_util._get_sentence_tokenizer.cache_clear()
    yield tmp_path
    nltk.data.clear_cache()
    nltk.tokenize._get_punkt_tokenizer.cache_clear()
    instructions_util._get_sentence_tokenizer.cache_clear()


def write_punkt(root):
    path = root / "tokenizers/punkt_tab/english"
    path.mkdir(parents=True)
    for directory in (path, path.parent, path.parent.parent):
        directory.chmod(0o700)
    save_punkt_params(PunktParameters(), dir=str(path))
    return path


@pytest.mark.parametrize("loader", LOADERS, ids=["single-en", "single-fi", "multi-en", "multi-fi"])
@pytest.mark.parametrize("damage", ["absent", "missing_table", "corrupt_table"])
def test_resource_failure_stops_construction_before_dataset_or_rewards(loader, damage, tokenizer_path, monkeypatch):
    if damage != "absent":
        path = write_punkt(tokenizer_path)
        if damage == "missing_table":
            (path / "ortho_context.tab").unlink()
        else:
            (path / "ortho_context.tab").write_text("word\tnot_an_integer\n")

    def forbidden_dataset(*args, **kwargs):
        raise AssertionError("Dataset loading must not run before resource preflight")

    monkeypatch.setattr("datasets.load_dataset", forbidden_dataset)
    monkeypatch.setattr("datasets.load_from_disk", forbidden_dataset)
    with pytest.raises(RuntimeError, match="IFEval tokenizer resources are missing or invalid") as caught:
        loader(dataset_name="not-a-real-dataset")
    expected_cause = {
        "absent": LookupError,
        "missing_table": (LookupError, FileNotFoundError),
        "corrupt_table": ValueError,
    }[damage]
    assert isinstance(caught.value.__cause__, expected_cause)
    if damage == "missing_table":
        assert "ortho_context.tab" in str(caught.value.__cause__)
    elif damage == "corrupt_table":
        assert "not_an_integer" in str(caught.value.__cause__)


@pytest.mark.parametrize(
    "module", [env, env_fi, mt_env, mt_env_fi], ids=["single-en", "single-fi", "multi-en", "multi-fi"]
)
def test_valid_synthetic_punkt_resources_enable_native_sentence_rewards(module, tokenizer_path):
    write_punkt(tokenizer_path)
    environment = module.load_environment(dataset_name="not-opened-during-construction", reasoning_model=False)
    assert not (tokenizer_path / "tokenizers/punkt_tab/finnish").exists()
    reward = next(func for func in environment.rubric._get_reward_funcs() if "ifeval_reward_func" in func.__name__)
    label = json.dumps(
        [
            {
                "instruction_id": ["length_constraints:number_sentences"],
                "kwargs": [{"num_sentences": 2, "relation": "at least"}],
            }
        ]
    )
    assert (
        reward(
            completion=[{"role": "assistant", "content": "First sentence. Another sentence."}], answer=label, state={}
        )
        == 1.0
    )
    assert reward(completion=[{"role": "assistant", "content": "Only one sentence."}], answer=label, state={}) == 0.0
