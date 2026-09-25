import io
import json

import numpy as np
import pytest

from dictate.engines import llama_cpp


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def engine_answering(monkeypatch, content, finish="stop"):
    """An engine whose server is replaced by a canned chat-completion answer."""
    sent = []

    def urlopen(request, timeout):
        sent.append(json.loads(request.data))
        choice = {"message": {"content": content}, "finish_reason": finish}
        return FakeResponse(json.dumps({"choices": [choice]}).encode())

    monkeypatch.setattr(llama_cpp.urllib.request, "urlopen", urlopen)
    engine = llama_cpp.LlamaCppEngine.__new__(llama_cpp.LlamaCppEngine)
    engine._port, engine._key, engine._hotwords = 1, "k", "papis"
    return engine, sent


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("language English<asr_text>Hello there.", "Hello there."),
        ("language None<asr_text>", ""),
        ("no prefix at all", "no prefix at all"),
        ("language English<asr_text>a <asr_text> b", "a <asr_text> b"),
        (None, ""),
    ],
)
def test_language_prefix_is_stripped(monkeypatch, content, expected):
    engine, _ = engine_answering(monkeypatch, content)
    assert engine._transcribe(np.zeros(16000, dtype=np.float32)) == expected


def test_hotwords_go_in_the_system_prompt(monkeypatch):
    engine, sent = engine_answering(monkeypatch, "language English<asr_text>x")
    engine._transcribe(np.zeros(16000, dtype=np.float32))
    assert sent[0]["messages"][0] == {"role": "system", "content": "papis"}
    assert sent[0]["max_tokens"] == 64 + 8


def test_output_limit_is_an_error_not_a_truncation(monkeypatch):
    engine, _ = engine_answering(monkeypatch, "language English<asr_text>cut", "length")
    with pytest.raises(RuntimeError, match="output limit"):
        engine._transcribe(np.zeros(16000, dtype=np.float32))
