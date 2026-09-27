import os
import signal
import subprocess
import sys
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
        self.recording = False

    def start(self) -> None:
        self.recording = True

    def alive(self) -> bool:
        return self.recording

    def stop(self) -> Path:
        self.recording = False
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


@pytest.fixture(autouse=True)
def notes(monkeypatch) -> list[str]:
    seen: list[str] = []
    monkeypatch.setattr(session, "notify", lambda title, *a, **k: seen.append(title))
    return seen


@pytest.fixture(autouse=True)
def private_data_dir(monkeypatch, tmp_path):
    # Rescued recordings go under $XDG_DATA_HOME; never the real one.
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))


@pytest.fixture(autouse=True)
def restore_signals():
    saved = {sig: signal.getsignal(sig) for sig in session.SESSION_SIGNALS}
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, session.SESSION_SIGNALS)


def send_when_recording(paths: session.Paths, sig: int) -> threading.Thread:
    # Thread-directed, so it stays pending on the main thread rather than this
    # thread, which does not block the signal.
    main = threading.main_thread().ident

    def run():
        deadline = time.monotonic() + 5
        while not paths.pidfile.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        if paths.pidfile.exists():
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


@pytest.mark.parametrize("content", ["999999999", "1"])
def test_stale_pidfile_is_removed(paths, content):
    paths.pidfile.write_text(content)
    assert session.live_pid(paths) is None
    assert not paths.pidfile.exists()


@pytest.mark.parametrize("content", ["", "garbage"])
def test_unreadable_pidfile_is_left_for_its_writer(paths, content):
    paths.pidfile.write_text(content)
    assert session.live_pid(paths) is None
    assert paths.pidfile.exists()


def test_orphan_recordings_keep_audio_and_drop_empty_files(paths, notes, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    empty, full = paths.wav(999999998), paths.wav(999999999)
    empty.write_bytes(b"RIFF")
    full.write_bytes(b"RIFF" + bytes(100))
    other = paths.root / "keep.txt"
    other.write_text("x")
    session._keep_orphan_recordings(paths)
    assert not empty.exists() and not full.exists()
    assert other.exists()
    (kept,) = (tmp_path / "data" / "dictate" / "failed").glob("failed-*-999999999.wav")
    assert kept.read_bytes() == b"RIFF" + bytes(100)
    assert notes == ["Recording from a crashed dictation"]


def test_orphan_that_vanishes_during_cleanup_is_skipped(paths, notes, monkeypatch):
    gone = paths.wav(999999999)
    gone.write_bytes(b"RIFF" + bytes(100))
    real_stat = Path.stat

    def vanishing_stat(self, *args, **kwargs):
        if self == gone:
            gone.unlink(missing_ok=True)
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", vanishing_stat)
    session._keep_orphan_recordings(paths)
    assert notes == []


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


def test_save_failure_still_copies(paths):
    def broken_save(text, wav, error):
        raise OSError("disk full")

    copied: list[str] = []
    result = session.run_session(
        paths,
        lambda: FakeEngine("kept"),
        0.1,
        recorder_factory=FakeRecorder,
        copy=copied.append,
        save=broken_save,
    )
    assert result == "copied"
    assert copied == ["kept"]


@pytest.mark.parametrize("keep_audio", [True, False])
def test_save_failure_after_transcription_rescues_audio(paths, tmp_path, monkeypatch, keep_audio):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    def broken_save(text, wav, error):
        raise OSError("disk full")

    copied: list[str] = []
    result = session.run_session(
        paths,
        lambda: FakeEngine("kept"),
        0.1,
        recorder_factory=FakeRecorder,
        copy=copied.append,
        save=broken_save,
        keep_audio=keep_audio,
    )
    assert (result, copied) == ("copied", ["kept"])
    rescued = list((tmp_path / "data" / "dictate" / "failed").glob("failed-*.wav"))
    assert len(rescued) == (1 if keep_audio else 0)
    assert not list(paths.root.glob("recording-*.wav"))


def test_unwritable_rescue_dir_still_copies(paths, tmp_path, monkeypatch):
    (tmp_path / "data").write_text("")  # a file, so nothing can be created under it
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    def broken_save(text, wav, error):
        raise OSError("disk full")

    copied: list[str] = []
    result = session.run_session(
        paths,
        lambda: FakeEngine("kept"),
        0.1,
        recorder_factory=FakeRecorder,
        copy=copied.append,
        save=broken_save,
    )
    assert (result, copied) == ("copied", ["kept"])
    assert len(list(paths.root.glob("failed-*.wav"))) == 1  # fell back to the runtime dir


def test_clipboard_failure_shows_text(paths, notes):
    def broken_copy(text):
        raise OSError("no display")

    result = session.run_session(
        paths, lambda: FakeEngine("kept"), 0.1, recorder_factory=FakeRecorder, copy=broken_copy
    )
    assert result == "failed"
    assert notes[-1] == "Clipboard failed"


def test_recorder_death_ends_session(paths, notes):
    class DyingRecorder(FakeRecorder):
        def alive(self) -> bool:
            return False

        def stop(self) -> Path:
            raise RecordingError("pw-record exited early")

    saved = []
    result = session.run_session(
        paths,
        lambda: FakeEngine("x"),
        5,
        recorder_factory=DyingRecorder,
        copy=lambda t: None,
        save=lambda text, wav, error: saved.append(error),
    )
    assert result == "failed"
    assert saved == []  # no file, nothing to keep


def test_recorder_death_keeps_what_was_recorded(paths, notes):
    class DyingRecorder(FakeRecorder):
        def alive(self) -> bool:
            return False

        def stop(self) -> Path:
            self.path.write_bytes(b"RIFF" + bytes(100))
            raise RecordingError("pw-record exited early")

    saved = []
    result = session.run_session(
        paths,
        lambda: FakeEngine("x"),
        5,
        recorder_factory=DyingRecorder,
        copy=lambda t: None,
        save=lambda text, wav, error: saved.append((text, wav.exists(), error)),
    )
    assert result == "failed"
    assert saved == [("", True, "recording: pw-record exited early")]


CHILD = """
import sys, time
from pathlib import Path
from dictate import session

class Recorder:
    def __init__(self, path):
        self.path, self.on = path, False
    def start(self):
        self.on = True
    def alive(self):
        return self.on
    def stop(self):
        self.on = False
        self.path.write_bytes(b"x")
        return self.path

class Engine:
    def transcribe(self, path):
        return "spoken"

def slow_engine():
    time.sleep(0.3)
    return Engine()

session.notify = lambda *a, **k: None
out = Path(sys.argv[1])
print(session.run_session(
    session.Paths(out.parent), slow_engine, 10,
    recorder_factory=Recorder, copy=out.write_text,
))
"""


def spawn_fake_session(paths: session.Paths) -> subprocess.Popen:
    # "dictate" and "_session" in argv make it look like a real session to _is_session.
    out = paths.root / "clipboard.txt"
    proc = subprocess.Popen(
        [sys.executable, "-c", CHILD, str(out), "dictate", "_session"],
        stdout=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 5
    while session.status(paths) != proc.pid:
        assert time.monotonic() < deadline, "session never became ready"
        time.sleep(0.02)
    return proc


def test_toggle_stops_session_in_other_process(paths):
    proc = spawn_fake_session(paths)
    assert session.toggle(paths, "en") == "stopping"
    stdout, _ = proc.communicate(timeout=10)
    assert stdout.strip() == "copied"
    assert (paths.root / "clipboard.txt").read_text() == "spoken"
    assert session.status(paths) is None


def test_cancel_in_other_process(paths):
    proc = spawn_fake_session(paths)
    assert session.cancel(paths) is True
    stdout, _ = proc.communicate(timeout=10)
    assert stdout.strip() == "cancelled"
    assert not (paths.root / "clipboard.txt").exists()


def test_session_found_via_ps_without_proc(paths, monkeypatch):
    monkeypatch.setattr(session, "HAS_PROC", False)
    proc = spawn_fake_session(paths)
    assert session.cancel(paths)
    stdout, _ = proc.communicate(timeout=10)
    assert stdout.strip() == "cancelled"
    assert not session._is_session(os.getpid())


def test_transcription_failure_keeps_audio(paths, notes):
    class BrokenEngine:
        def transcribe(self, wav_path: Path) -> str:
            raise RuntimeError("decoder crashed")

    saved = []
    result = session.run_session(
        paths,
        BrokenEngine,
        0.1,
        recorder_factory=FakeRecorder,
        copy=lambda t: None,
        save=lambda text, wav, error: saved.append((text, wav.exists(), error)),
    )
    assert result == "failed"
    assert saved == [("", True, "decoder crashed")]


def test_failed_save_after_failed_transcription_rescues_audio(paths, notes, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    class BrokenEngine:
        def transcribe(self, wav_path: Path) -> str:
            raise RuntimeError()

    def broken_save(text, wav, error):
        assert error == "RuntimeError"
        raise OSError("disk full")

    result = session.run_session(
        paths,
        BrokenEngine,
        0.1,
        recorder_factory=FakeRecorder,
        copy=lambda t: None,
        save=broken_save,
    )
    assert result == "failed"
    assert (tmp_path / "data" / "dictate").stat().st_mode & 0o777 == 0o700
    rescued = list((tmp_path / "data" / "dictate" / "failed").glob("failed-*.wav"))
    assert len(rescued) == 1 and rescued[0].read_bytes() == b"RIFF"
    assert not list(paths.root.glob("recording-*.wav"))


def test_postprocess_applies_and_a_failing_one_keeps_the_text(paths, notes):
    copied: list[str] = []
    session.run_session(
        paths,
        lambda: FakeEngine("raw text"),
        0.1,
        recorder_factory=FakeRecorder,
        copy=copied.append,
        postprocess=str.upper,
    )
    session.run_session(
        paths,
        lambda: FakeEngine("raw text"),
        0.1,
        recorder_factory=FakeRecorder,
        copy=copied.append,
        postprocess=lambda t: 1 / 0,
    )
    assert copied == ["RAW TEXT", "raw text"]


def test_toggle_checks_before_starting_but_not_before_stopping(paths):
    def refuse():
        raise session.ConfigError("broken config")

    with pytest.raises(session.ConfigError):
        session.toggle(paths, "en", before_start=refuse)
    proc = spawn_fake_session(paths)
    assert session.toggle(paths, "en", before_start=refuse) == "stopping"
    stdout, _ = proc.communicate(timeout=10)
    assert stdout.strip() == "copied"
