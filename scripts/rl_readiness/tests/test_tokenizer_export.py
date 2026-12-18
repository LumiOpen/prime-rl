import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from prime_rl.configs.trainer import TokenizerConfig
from prime_rl.trainer.tokenizer import setup_tokenizer


def tokenizer_asset(path, pad_token="<pad>", eos_token="<eos>"):
    backend = Tokenizer(WordLevel({"<pad>": 0, "<eos>": 1, "<unk>": 2, "hello": 3}, unk_token="<unk>"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token=pad_token,
                                       eos_token=eos_token, unk_token="<unk>")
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


@pytest.mark.parametrize("from_file", [False, True])
def test_explicit_template_override_preserves_pad(tmp_path, from_file):
    original = tokenizer_asset(tmp_path / "source")
    template = "{{ messages[0].content }}<eos>"
    path = tmp_path / "template.jinja"
    path.write_text(template)
    configured = setup_tokenizer(TokenizerConfig(name=str(tmp_path / "source"),
                                                chat_template=str(path) if from_file else template))
    assert configured.pad_token_id == original.pad_token_id
    assert configured.chat_template == template
