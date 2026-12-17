import re


def require_ifeval_tokenizers() -> None:
    """Fail before sampling if the registered checkers cannot tokenize text."""
    import nltk

    # Finnish checkers inherit these English tokenizer calls. Changing the
    # scoring language is a separate protocol change, not a resource repair.
    try:
        tokenizer = nltk.data.load("nltk:tokenizers/punkt/english.pickle", cache=False)
        tokenizer.tokenize("First sentence. Another sentence.")
        nltk.word_tokenize("First sentence. Another sentence.")
    except (LookupError, OSError, ValueError) as exc:
        raise RuntimeError(
            "IFEval tokenizer resources are missing or invalid. Install the pinned NLTK "
            "Punkt resources required by this runtime (including punkt_tab on current "
            "NLTK), and set NLTK_DATA before starting workers. No resources were downloaded."
        ) from exc


def strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> blocks so reward functions only see the final answer.

    Handles three cases:
    1. Full <think>...</think> block — remove it (including truncated unclosed tag)
    2. Response starts inside a think block (chat template pre-fills '<think>',
       so generation begins mid-reasoning with no opening tag): strip up to </think>
    3. No think tags — return as-is
    """
    if "<think>" in text:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)
        return text.strip()
    if "</think>" in text:
        text = text[text.index("</think>") + len("</think>"):]
        return text.strip()
    return text.strip()
