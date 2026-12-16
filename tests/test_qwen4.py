"""Qwen4-based releases (namuax/hvme-lm-35b): tool markup as special tokens, tokenizer-compat/ subfolder, and engine errors the loop can report."""
from types import SimpleNamespace

from hvme.lm import tools
from hvme.providers import remote


def _tok(special: bool):
    return SimpleNamespace(added_tokens_decoder={1: SimpleNamespace(content="<tool_call>", special=special),
                                                 2: SimpleNamespace(content="</tool_call>", special=special)})


def test_special_tool_tokens():
    assert remote.special_tool_tokens(_tok(True)) and not remote.special_tool_tokens(_tok(False))


def test_load_tokenizer_prefers_tokenizer_compat(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(remote.AutoTokenizer, "from_pretrained", lambda p, **kw: seen.append((str(p), kw)))
    remote.load_tokenizer(str(tmp_path))
    (tmp_path / "tokenizer-compat").mkdir()
    remote.load_tokenizer(str(tmp_path), padding_side="left")
    assert seen == [(str(tmp_path), {}), (str(tmp_path / "tokenizer-compat"), {"padding_side": "left"})]


def test_zero_division_in_the_engine_is_reported_to_the_model(monkeypatch):
    # a division by zero inside the engine (e.g. a PN/PS bound whose denominator is 0) comes back as an error message, not a crash of the tool loop
    def boom(args, repair=True):
        raise ZeroDivisionError("float division by zero")
    monkeypatch.setattr(tools, "run", boom)
    assert tools._execute("causal_engine", {}).startswith("error:")
