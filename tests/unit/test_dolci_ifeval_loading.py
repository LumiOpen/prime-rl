import json

import pytest
from datasets import Dataset

from dolci_ifeval_env.env import load_environment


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
