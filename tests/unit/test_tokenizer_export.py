import json
import subprocess
import sys

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from prime_rl.configs.trainer import TokenizerConfig
from prime_rl.trainer.tokenizer import setup_tokenizer


def tokenizer_asset(path, pad_token="<pad>", eos_token="<eos>"):
    backend = Tokenizer(WordLevel({"<pad>": 0, "<eos>": 1, "<unk>": 2, "hello": 3}, unk_token="<unk>"))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token=pad_token, eos_token=eos_token, unk_token="<unk>"
    )
    tokenizer.chat_template = "{% for message in messages %}{{ message.content }}{% endfor %}"
    tokenizer.save_pretrained(path)
    return AutoTokenizer.from_pretrained(path)


@pytest.mark.parametrize("pad_token,eos_token", [("<pad>", "<eos>"), ("<eos>", "<eos>"), ("<pad>", None)])
def test_existing_special_tokens_survive_native_setup_and_export(tmp_path, pad_token, eos_token):
    source = tmp_path / "source"
    original = tokenizer_asset(source, pad_token, eos_token)
    configured = setup_tokenizer(TokenizerConfig(name=str(source)))
    configured.save_pretrained(tmp_path / "export")
    exported = AutoTokenizer.from_pretrained(tmp_path / "export")
    for tokenizer in (configured, exported):
        assert tokenizer.special_tokens_map == original.special_tokens_map
        assert tokenizer.pad_token_id == original.pad_token_id
        assert tokenizer.eos_token_id == original.eos_token_id
        assert tokenizer.get_vocab() == original.get_vocab()
        assert tokenizer.chat_template == original.chat_template
        assert tokenizer.encode("hello") == original.encode("hello")


def test_missing_pad_uses_existing_eos_without_new_vocabulary(tmp_path):
    original = tokenizer_asset(tmp_path / "source", None)
    configured = setup_tokenizer(TokenizerConfig(name=str(tmp_path / "source")))
    assert configured.pad_token_id == original.eos_token_id
    assert configured.get_vocab() == original.get_vocab()
    configured.save_pretrained(tmp_path / "export")
    exported = AutoTokenizer.from_pretrained(tmp_path / "export")
    assert exported.pad_token_id == exported.eos_token_id == original.eos_token_id


def test_missing_pad_and_eos_fails_actionably(tmp_path):
    tokenizer_asset(tmp_path / "source", None, None)
    with pytest.raises(ValueError, match="pad token or an EOS token"):
        setup_tokenizer(TokenizerConfig(name=str(tmp_path / "source")))


def test_added_special_token_metadata_survives_export(tmp_path):
    backend = Tokenizer(WordLevel({"<unk>": 0, "hello": 1}, unk_token="<unk>"))
    original = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    original.add_special_tokens({"pad_token": "<pad>", "eos_token": "<|im_end|>"})
    original.chat_template = "{{ messages[0].content }}<|im_end|>"
    source, exported = tmp_path / "source", tmp_path / "export"
    original.save_pretrained(source)
    configured = setup_tokenizer(TokenizerConfig(name=str(source)))
    configured.save_pretrained(exported)
    reloaded = AutoTokenizer.from_pretrained(exported)
    assert original.pad_token_id != original.eos_token_id
    assert original.pad_token_id >= original.vocab_size
    for tokenizer in (configured, reloaded):
        assert tokenizer.special_tokens_map == original.special_tokens_map
        assert tokenizer.get_added_vocab() == original.get_added_vocab()
        assert tokenizer.get_vocab() == original.get_vocab()
        assert tokenizer.pad_token_id == original.pad_token_id
        assert tokenizer.eos_token_id == original.eos_token_id
        assert tokenizer.chat_template == original.chat_template
        assert tokenizer.encode("<pad>") == original.encode("<pad>")
        assert tokenizer.encode("<|im_end|>") == original.encode("<|im_end|>")
    source_config = json.loads((source / "tokenizer_config.json").read_text())
    exported_config = json.loads((exported / "tokenizer_config.json").read_text())
    assert "pad_token" in source_config
    assert "eos_token" in source_config
    source_tokens = json.loads((source / "tokenizer.json").read_text())["added_tokens"]
    exported_tokens = json.loads((exported / "tokenizer.json").read_text())["added_tokens"]
    assert exported_tokens == source_tokens
    for token in ("<pad>", "<|im_end|>"):
        assert any(entry["content"] == token and entry["special"] for entry in source_tokens)
    for key in ("pad_token", "eos_token", "added_tokens_decoder", "chat_template"):
        assert exported_config.get(key) == source_config.get(key)
    special_map = source / "special_tokens_map.json"
    if special_map.exists():
        assert json.loads((exported / special_map.name).read_text()) == json.loads(special_map.read_text())


def test_tokenizer_import_does_not_load_training_model():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import prime_rl.trainer.tokenizer; "
                "assert 'prime_rl.trainer.model' not in sys.modules; "
                "assert 'prime_rl.trainer.rl.train' not in sys.modules; "
                "assert 'prime_rl.trainer.sft.train' not in sys.modules"
            ),
        ],
        check=True,
    )


@pytest.mark.parametrize("from_file", [False, True])
def test_explicit_template_override_preserves_pad(tmp_path, from_file):
    original = tokenizer_asset(tmp_path / "source")
    template = "{{ messages[0].content }}<eos>"
    path = tmp_path / "template.jinja"
    path.write_text(template)
    configured = setup_tokenizer(
        TokenizerConfig(name=str(tmp_path / "source"), chat_template=str(path) if from_file else template)
    )
    assert configured.pad_token_id == original.pad_token_id
    assert configured.chat_template == template
