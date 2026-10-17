import contextlib
import inspect
import io
import itertools
import json
import os
import signal
import subprocess
import time

import numpy as np
import pytest

from dictate.engines import llama_cpp


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def engine_answering(monkeypatch, content, finish="stop", language="English"):
    """An engine whose server is replaced by canned chat-completion answers.

    `content` is one answer for every request, or a list: one answer per request in turn.
    """
    sent = []
    answers = iter(content) if isinstance(content, list) else itertools.repeat(content)

    def urlopen(request, timeout):
        sent.append(json.loads(request.data))
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        choice = {"message": {"content": answer}, "finish_reason": finish}
        return FakeResponse(json.dumps({"choices": [choice]}).encode())

    monkeypatch.setattr(llama_cpp.urllib.request, "urlopen", urlopen)
    engine = llama_cpp.LlamaCppEngine.__new__(llama_cpp.LlamaCppEngine)
    engine._port, engine._key, engine._hotwords = 1, "k", "papis"
    engine._language = language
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


AUDIO = np.zeros(16000, dtype=np.float32)


def test_a_segment_in_the_right_language_is_asked_once(monkeypatch):
    engine, sent = engine_answering(monkeypatch, "language English<asr_text>Hello.")
    assert engine._transcribe(AUDIO) == "Hello."
    assert len(sent) == 1


@pytest.mark.parametrize("label", ["Finnish", "Chinese"])
def test_a_segment_named_as_another_language_is_asked_again_in_the_set_one(monkeypatch, label):
    first = f"language {label}<asr_text>哭出哭出点儿。"
    engine, sent = engine_answering(
        monkeypatch, [first, "language English<asr_text>See how it did."]
    )
    assert engine._transcribe(AUDIO) == "See how it did."
    assert len(sent) == 2


@pytest.mark.parametrize("label", ["english", "English ", "ENGLISH"])
def test_the_label_is_compared_ignoring_case_and_spaces(monkeypatch, label):
    engine, sent = engine_answering(monkeypatch, f"language {label}<asr_text>Hello.")
    assert engine._transcribe(AUDIO) == "Hello."
    assert len(sent) == 1


def test_a_failed_retry_keeps_the_first_answer(monkeypatch):
    first = "language Finnish<asr_text>Siitä hoidit."
    engine, sent = engine_answering(monkeypatch, [first, OSError("connection reset")])
    assert engine._transcribe(AUDIO) == "Siitä hoidit."
    assert len(sent) == 2


@pytest.mark.parametrize("body", [b"not json", b"{}", b'{"choices": []}', b'{"choices": [{}]}'])
def test_a_malformed_answer_is_a_clear_error_and_a_failed_retry_keeps_the_first(monkeypatch, body):
    engine, sent = engine_answering(monkeypatch, "language Finnish<asr_text>Siitä hoidit.")
    real = llama_cpp.urllib.request.urlopen
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        return real(request, timeout) if len(calls) == 1 else FakeResponse(body)

    monkeypatch.setattr(llama_cpp.urllib.request, "urlopen", urlopen)
    assert engine._transcribe(AUDIO) == "Siitä hoidit."
    with pytest.raises(RuntimeError, match="unexpected answer"):
        engine._ask(AUDIO)  # the same body as a first answer
    assert len(sent) == 1


def test_only_the_default_profile_is_held_to_english():
    # A custom llama-cpp profile without a language keeps the model's own choice.
    default = inspect.signature(llama_cpp.LlamaCppEngine).parameters["language"].default
    assert default == "auto"


def test_a_failed_first_answer_is_still_an_error(monkeypatch):
    engine, _ = engine_answering(monkeypatch, [OSError("connection reset")])
    with pytest.raises(RuntimeError, match="request failed"):
        engine._transcribe(AUDIO)


def test_the_retry_fixes_the_language_and_keeps_everything_else(monkeypatch):
    engine, sent = engine_answering(
        monkeypatch, ["language Finnish<asr_text>Siitä hoidit.", "language English<asr_text>x"]
    )
    engine._transcribe(AUDIO)
    first, retry = sent
    assert retry["messages"][:-1] == first["messages"]  # hotwords and the audio are the same
    assert retry["messages"][-1] == {"role": "assistant", "content": "language English<asr_text>"}
    assert retry["max_tokens"] == first["max_tokens"]


def test_a_segment_without_speech_stays_empty_and_is_not_asked_again(monkeypatch):
    engine, sent = engine_answering(monkeypatch, "language None<asr_text>")
    assert engine._transcribe(AUDIO) == ""
    assert len(sent) == 1


@pytest.mark.parametrize("content", ["language Finnish<asr_text>", "language Chinese<asr_text>  "])
def test_a_wrong_language_with_no_text_is_not_asked_again(monkeypatch, content):
    engine, sent = engine_answering(monkeypatch, content)
    assert engine._transcribe(AUDIO) == ""
    assert len(sent) == 1


def test_auto_lets_the_model_name_its_language(monkeypatch):
    engine, sent = engine_answering(monkeypatch, "language Chinese<asr_text>你好。", language=None)
    assert engine._transcribe(AUDIO) == "你好。"
    assert len(sent) == 1


@pytest.mark.parametrize(
    ("setting", "expected"),
    [
        ("English", "English"),
        (" Persian ", "Persian"),
        ("english", "English"),
        ("PERSIAN", "Persian"),
        ("auto", None),
        ("AUTO", None),
        ("", None),
    ],
)
def test_the_language_setting(setting, expected):
    assert llama_cpp.LlamaCppEngine._normalize_language(setting) == expected


def test_hotwords_go_in_the_system_prompt(monkeypatch):
    engine, sent = engine_answering(monkeypatch, "language English<asr_text>x")
    engine._transcribe(np.zeros(16000, dtype=np.float32))
    assert sent[0]["messages"][0] == {"role": "system", "content": "papis"}
    assert sent[0]["max_tokens"] == 64 + 8


def test_output_limit_is_an_error_not_a_truncation(monkeypatch):
    engine, _ = engine_answering(monkeypatch, "language English<asr_text>cut", "length")
    with pytest.raises(RuntimeError, match="output limit"):
        engine._transcribe(np.zeros(16000, dtype=np.float32))


def _gone(pid, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def supervise():
    """Start the supervisor over a stand-in server; returns (supervisor, server pid)."""
    started = []

    def start(parent_pid):
        # sh prints its pid, then becomes sleep: that pid is the supervised server.
        command = "sh -c 'echo $$; exec sleep 30'"
        sup = subprocess.Popen(
            [llama_cpp.BASH, "-c", llama_cpp.supervised(command, parent_pid)],
            stdout=subprocess.PIPE,
            text=True,
        )
        server = int(sup.stdout.readline())
        started.append((sup, server))
        return sup, server

    yield start
    for sup, server in started:
        sup.kill()
        sup.wait()
        sup.stdout.close()
        with contextlib.suppress(ProcessLookupError):
            os.kill(server, signal.SIGKILL)


def test_supervisor_kills_the_server_when_the_parent_exits(supervise):
    parent = subprocess.Popen(["sleep", "30"])
    sup, server = supervise(parent.pid)
    parent.kill()
    parent.wait()
    assert sup.wait(timeout=5) == 128 + signal.SIGKILL
    assert _gone(server)


def test_supervisor_exits_with_the_server_status(supervise):
    sup, server = supervise(os.getpid())
    os.kill(server, signal.SIGSEGV)
    assert sup.wait(timeout=5) == 128 + signal.SIGSEGV
