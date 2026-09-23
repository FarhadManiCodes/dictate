import os
import signal
import threading
import time
from pathlib import Path

import pytest

from dictate import session
from dictate.recorder import RecordingError


class FakeRecorder:
    def __init__(self, path: Path, fail: bool = False):
        self.path = path
        self.fail = fail

    def start(self) -> None:
        pass

    def stop(self) -> Path:
        if self.fail:
            raise RecordingError("no mic")
        self.path.write_bytes(b"RIFF")
        return self.path


class FakeEngine:
    def __init__(self, text: str):
        self.text = text

    def transcribe(self, wav_path: Path) -> str:
        assert wav_path.exists()
        return self.text


@pytest.fixture
def paths(tmp_path) -> session.Paths:
    return session.Paths(tmp_path)


@pytest.fixture
def notes(monkeypatch) -> list[str]:
    seen: list[str] = []
    monkeypatch.setattr(session, "notify", lambda title, *a, **k: seen.append(title))
    return seen


@pytest.fixture(autouse=True)
def restore_signals():
    saved = {sig: signal.getsignal(sig) for sig in session.SESSION_SIGNALS}
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, session.SESSION_SIGNALS)


def send_when_recording(paths: session.Paths, sig: int) -> threading.Thread:
    # Thread-directed, so it reaches the main thread's sigtimedwait rather than this
    # thread, which does not block the signal.
    main = threading.main_thread().ident

    def run():
        deadline = time.monotonic() + 5
        while not paths.pidfile.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        signal.pthread_kill(main, sig)

    thread = threading.Thread(target=run)
    thread.start()
    return thread


def run(paths, text="hello world", max_seconds=5.0, recorder_fails=False):
    copied: list[str] = []
    result = session.run_session(
        paths,
        lambda: FakeEngine(text),
        max_seconds,
        recorder_factory=lambda p: FakeRecorder(p, fail=recorder_fails),
        copy=copied.append,
    )
    return result, copied


def test_stop_transcribes_and_copies(paths, notes):
    sender = send_when_recording(paths, session.STOP)
    result, copied = run(paths)
    sender.join()
    assert result == "copied"
    assert copied == ["hello world"]
    assert notes[-1] == "Copied"
    assert not paths.pidfile.exists()
    assert not list(paths.root.glob("recording-*.wav"))


def test_cancel_discards(paths, notes):
    sender = send_when_recording(paths, session.CANCEL)
    result, copied = run(paths)
    sender.join()
    assert result == "cancelled"
    assert copied == []
    assert not list(paths.root.glob("recording-*.wav"))


def test_timeout_still_transcribes(paths, notes):
    result, copied = run(paths, max_seconds=0.1)
    assert result == "copied"
    assert copied == ["hello world"]


def test_empty_transcript_leaves_clipboard(paths, notes):
    result, copied = run(paths, text="", max_seconds=0.1)
    assert result == "empty"
    assert copied == []


def test_recorder_failure_reports(paths, notes):
    result, copied = run(paths, max_seconds=0.1, recorder_fails=True)
    assert result == "failed"
    assert notes[-1] == "Dictation failed"
    assert not paths.pidfile.exists()


def test_engine_load_failure_reports(paths, notes):
    def broken():
        raise RuntimeError("no model")

    result = session.run_session(
        paths, broken, 0.1, recorder_factory=FakeRecorder, copy=lambda t: None
    )
    assert result == "failed"


@pytest.mark.parametrize("content", ["garbage", "999999999", "1"])
def test_stale_pidfile_is_removed(paths, content):
    paths.pidfile.write_text(content)
    assert session.live_pid(paths) is None
    assert not paths.pidfile.exists()


def test_orphan_recordings_are_removed(paths):
    orphan = paths.wav(999999999)
    orphan.write_bytes(b"")
    other = paths.root / "keep.txt"
    other.write_text("x")
    session._remove_orphan_recordings(paths)
    assert not orphan.exists()
    assert other.exists()


def test_status_and_cancel_when_idle(paths):
    assert session.status(paths) is None
    assert session.cancel(paths) is False


def test_preview_truncates():
    assert session.preview("short") == "short"
    long = "word " * 40
    assert len(session.preview(long)) == 80
    assert session.preview(long).endswith("…")


def test_pid_is_session_uses_cmdline(paths):
    assert not session._is_session(os.getpid())
