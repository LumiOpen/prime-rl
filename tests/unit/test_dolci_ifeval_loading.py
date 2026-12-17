import json

import nltk
import pytest
from datasets import Dataset
from dolci_ifeval_env.env import load_environment
from ifeval_env.IFEvalG import instructions_util
from nltk.tokenize.punkt import PunktParameters, save_punkt_params


@pytest.fixture(autouse=True)
def synthetic_tokenizer(tmp_path, monkeypatch):
    resource = tmp_path / "nltk/tokenizers/punkt_tab/english"
    resource.mkdir(parents=True)
    for directory in (resource, resource.parent, resource.parent.parent, resource.parent.parent.parent):
        directory.chmod(0o700)
    monkeypatch.setattr(nltk.data, "path", [str(tmp_path / "nltk")])
    save_punkt_params(PunktParameters(), dir=str(resource))
    nltk.data.clear_cache()
    nltk.tokenize._get_punkt_tokenizer.cache_clear()
    instructions_util._get_sentence_tokenizer.cache_clear()
    yield
    nltk.data.clear_cache()
    nltk.tokenize._get_punkt_tokenizer.cache_clear()
    instructions_util._get_sentence_tokenizer.cache_clear()


@pytest.mark.parametrize("storage", ["saved_dataset", "parquet_directory"])
def test_local_ifeval_inputs_preserve_filtering_and_constraints(tmp_path, storage):
    constraints = [{"instruction_id": ["keywords:existence"], "kwargs": [{"keywords": ["apple"]}]}]
    rows = [
        {"prompt": "user: Say apple.", "dataset": ["ifeval"], "ground_truth": json.dumps(constraints)},
        {"prompt": "user: Another task.", "dataset": ["general-quality"], "ground_truth": "[]"},
    ]
    dataset = Dataset.from_list(rows)
    if storage == "saved_dataset":
        dataset.save_to_disk(str(tmp_path))
        assert (tmp_path / "state.json").is_file()
        assert not (tmp_path / "dataset_state.json").exists()
    else:
        dataset.to_parquet(str(tmp_path / "train.parquet"))
    env = load_environment(dataset_name=str(tmp_path), system_prompt="", reasoning_model=False)
    actual = env.get_dataset()
    assert len(actual) == 1
    assert actual[0]["prompt"] == [{"role": "user", "content": "Say apple."}]
    assert json.loads(actual[0]["answer"]) == constraints
    reward = env.rubric._get_reward_funcs()[0]
    assert reward(completion=[{"role": "assistant", "content": "An apple."}], answer=actual[0]["answer"]) == 1.0
    assert reward(completion=[{"role": "assistant", "content": "A pear."}], answer=actual[0]["answer"]) == 0.0
