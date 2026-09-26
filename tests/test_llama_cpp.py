import contextlib
import io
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
