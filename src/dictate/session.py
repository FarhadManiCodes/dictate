"""Toggle-session lifecycle.

`toggle` either starts a detached session process or signals the running one. The session
records while the engine loads in a thread, then transcribes on stop and copies the text.
"""

import fcntl
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from dictate import engines
from dictate.desktop import copy_to_clipboard, notify
from dictate.recorder import Recorder, RecordingError

STOP = signal.SIGUSR1
CANCEL = signal.SIGUSR2
SESSION_SIGNALS = {STOP, CANCEL, signal.SIGTERM, signal.SIGINT}
STARTUP_TIMEOUT = 5.0


def runtime_dir() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/dictate-{os.getuid()}"
    path = Path(base) / "dictate"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


@dataclass
class Paths:
    root: Path

    @property
    def pidfile(self) -> Path:
        return self.root / "session.pid"

    @property
    def lockfile(self) -> Path:
        return self.root / "lock"

    def wav(self, pid: int) -> Path:
        return self.root / f"recording-{pid}.wav"

    @property
    def log(self) -> Path:
        return self.root / "session.log"


@contextmanager
def locked(paths: Paths) -> Iterator[None]:
    with open(paths.lockfile, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def _is_session(pid: int) -> bool:
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return b"dictate" in cmdline and b"_session" in cmdline


def live_pid(paths: Paths) -> int | None:
    """Return the running session's pid, removing a stale pidfile."""
    try:
        pid = int(paths.pidfile.read_text())
    except (OSError, ValueError):
        paths.pidfile.unlink(missing_ok=True)
        return None
    if _is_session(pid):
        return pid
    paths.pidfile.unlink(missing_ok=True)
    return None


def spawn_session(paths: Paths, profile: str) -> subprocess.Popen:
    with open(paths.log, "w") as log:
        return subprocess.Popen(
            [sys.executable, "-m", "dictate", "_session", "--profile", profile],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )


def _wait_until_ready(paths: Paths, proc: subprocess.Popen) -> bool:
    # The session writes its pidfile only after blocking signals, so a quick second
    # press can never kill it with an unhandled SIGUSR1.
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        if live_pid(paths) == proc.pid:
            return True
        if proc.poll() is not None:
            return False
        time.sleep(0.02)
    return False


def toggle(paths: Paths, profile: str) -> str:
    with locked(paths):
        pid = live_pid(paths)
        if pid is not None:
            os.kill(pid, STOP)
            return "stopping"
        proc = spawn_session(paths, profile)
        if not _wait_until_ready(paths, proc):
            notify("Dictation failed", f"session did not start; see {paths.log}", "critical")
            return "failed"
        return "started"


def cancel(paths: Paths) -> bool:
    with locked(paths):
        pid = live_pid(paths)
        if pid is None:
            return False
        os.kill(pid, CANCEL)
        return True


def status(paths: Paths) -> int | None:
    with locked(paths):
        return live_pid(paths)


def preview(text: str, limit: int = 80) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class _Loader(threading.Thread):
    def __init__(self, factory: Callable[[], engines.Engine]):
        super().__init__(daemon=True)
        self._factory = factory
        self.engine: engines.Engine | None = None
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            self.engine = self._factory()
        except BaseException as exc:
            self.error = exc


def run_session(
    paths: Paths,
    engine_factory: Callable[[], engines.Engine],
    max_seconds: float,
    recorder_factory: Callable[[Path], Recorder] = Recorder,
    copy: Callable[[str], None] = copy_to_clipboard,
) -> str:
    """Run one recording session and return how it ended."""
    pid = os.getpid()
    _remove_orphan_recordings(paths)
    # Children inherit the signal mask, so pw-record must start before signals are blocked
    # (it stops on SIGINT). Nobody signals us until the pidfile exists.
    recorder = recorder_factory(paths.wav(pid))
    recorder.start()
    signal.pthread_sigmask(signal.SIG_BLOCK, SESSION_SIGNALS)
    paths.pidfile.write_text(str(pid))
    try:
        loader = _Loader(engine_factory)
        loader.start()
        notify("Recording…", "Press again to stop", timeout_ms=0)

        info = signal.sigtimedwait(SESSION_SIGNALS, max_seconds)
        timed_out = info is None
        cancelled = not timed_out and info.si_signo != STOP
        _release(paths, pid)

        try:
            wav = recorder.stop()
        except RecordingError as exc:
            if cancelled:
                return "cancelled"
            notify("Dictation failed", f"recording: {exc}", "critical")
            return "failed"

        if cancelled:
            notify("Dictation cancelled", timeout_ms=1500)
            return "cancelled"

        notify("Transcribing…", "Max length reached" if timed_out else "", timeout_ms=0)
        loader.join()
        if loader.engine is None:
            notify("Dictation failed", f"model: {loader.error}", "critical")
            return "failed"
        text = loader.engine.transcribe(wav)
        if not text:
            notify("No speech detected", timeout_ms=2000)
            return "empty"
        copy(text)
        notify("Copied", preview(text), timeout_ms=4000)
        return "copied"
    except Exception as exc:
        notify("Dictation failed", str(exc), "critical")
        raise
    finally:
        _release(paths, pid)
        paths.wav(pid).unlink(missing_ok=True)


def _remove_orphan_recordings(paths: Paths) -> None:
    for wav in paths.root.glob("recording-*.wav"):
        pid = wav.stem.removeprefix("recording-")
        if not (pid.isdigit() and _is_session(int(pid))):
            wav.unlink(missing_ok=True)


def _release(paths: Paths, pid: int) -> None:
    """Hand the hotkey to a new session while this one finishes transcribing."""
    with locked(paths):
        if live_pid(paths) == pid:
            paths.pidfile.unlink()
    for sig in (STOP, CANCEL):
        signal.signal(sig, signal.SIG_IGN)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, SESSION_SIGNALS)
