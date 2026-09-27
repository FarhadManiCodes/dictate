"""Toggle-session lifecycle.

`toggle` either starts a detached session process or signals the running one. The session
records while the engine loads in a thread, then transcribes on stop and copies the text.
"""

import fcntl
import os
import pwd
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from dictate import engines
from dictate.config import ConfigError
from dictate.desktop import copy_to_clipboard, notify
from dictate.recorder import Recorder, RecordingError

STOP = signal.SIGUSR1
CANCEL = signal.SIGUSR2
SESSION_SIGNALS = {STOP, CANCEL, signal.SIGTERM, signal.SIGINT}
# The Mac session first waits for the microphone, and a first launch is scanned by macOS.
STARTUP_TIMEOUT = 10.0 if sys.platform == "darwin" else 5.0
HAS_PROC = Path("/proc/self").exists()  # Linux; elsewhere ps
POLL_SECONDS = 0.05
WAV_HEADER = 44  # bytes; a WAV no longer than this holds no audio


def runtime_dir() -> Path:
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        path = Path(xdg) / "dictate"
    elif sys.platform == "darwin":
        # Not $TMPDIR, which a Shortcuts-launched toggle and a Terminal cancel could see
        # differently. From the account, not $HOME, for the same reason.
        path = Path(pwd.getpwuid(os.getuid()).pw_dir) / "Library/Caches/dictate"
    else:
        path = Path(tempfile.gettempdir()) / f"dictate-{os.getuid()}"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.stat().st_uid != os.getuid():  # /tmp is shared: someone else may have made it
        raise ConfigError(f"{path} belongs to another user")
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

    @property
    def log(self) -> Path:
        return self.root / "session.log"

    def wav(self, pid: int) -> Path:
        return self.root / f"recording-{pid}.wav"


@contextmanager
def locked(paths: Paths) -> Iterator[None]:
    with open(paths.lockfile, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def _cmdline(pid: int) -> list[str]:
    if HAS_PROC:
        try:
            return Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            return []
    try:
        out = subprocess.run(
            ["ps", "-ww", "-o", "command=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return out.stdout.split()


def _is_session(pid: int) -> bool:
    cmdline = _cmdline(pid)
    return "dictate" in cmdline and "_session" in cmdline


def _pidfile_pid(paths: Paths) -> int | None:
    try:
        return int(paths.pidfile.read_text())
    except (OSError, ValueError):
        return None


def live_pid(paths: Paths) -> int | None:
    """Return the running session's pid, removing the pidfile if its process is gone."""
    pid = _pidfile_pid(paths)
    if pid is None:
        return None
    if _is_session(pid):
        return pid
    paths.pidfile.unlink(missing_ok=True)
    return None


def _write_pidfile(paths: Paths, pid: int) -> None:
    tmp = paths.pidfile.with_suffix(".tmp")
    tmp.write_text(str(pid))
    os.replace(tmp, paths.pidfile)


def _signal(pid: int, sig: int) -> bool:
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        return False
    return True


def spawn_session(paths: Paths, profile: str) -> subprocess.Popen:
    with open(paths.log, "a") as log:
        return subprocess.Popen(
            # -P: don't put the cwd on sys.path, so a stray dictate/ there can't shadow us.
            [sys.executable, "-P", "-m", "dictate", "_session", "--profile", profile],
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
        if _pidfile_pid(paths) == proc.pid:  # our own child: no need to check its argv
            return True
        if proc.poll() is not None:
            return False
        time.sleep(0.02)
    return False


def toggle(paths: Paths, profile: str, before_start: Callable[[], object] = lambda: None) -> str:
    """Stop the running session, or start one after `before_start` (which may raise)."""
    with locked(paths):
        pid = live_pid(paths)
        if pid is not None and _signal(pid, STOP):
            return "stopping"
        before_start()
        proc = spawn_session(paths, profile)
        if _wait_until_ready(paths, proc):
            return "started"
        proc.kill()
        notify("Dictation failed", f"session did not start; see {paths.log}", "critical")
        return "failed"


def cancel(paths: Paths) -> bool:
    with locked(paths):
        pid = live_pid(paths)
        return pid is not None and _signal(pid, CANCEL)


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


def _wait_for_signal(recorder: Recorder, max_seconds: float) -> int | None:
    """Return the signal that ended recording, or None on timeout or recorder death."""
    # Polls sigpending rather than sigtimedwait, which macOS lacks. The signals are blocked,
    # so sigwait on a pending one returns at once. macOS's sigpending sees only this thread,
    # so no thread may exist before the mask is set: every thread must block these signals.
    deadline = time.monotonic() + max_seconds
    while time.monotonic() < deadline:
        if pending := signal.sigpending() & SESSION_SIGNALS:
            return signal.sigwait(pending)
        if not recorder.alive():
            return None
        time.sleep(POLL_SECONDS)
    return None


def _release(paths: Paths, pid: int) -> bool:
    """Give up the pidfile and restore default signal handling.

    Returns whether a cancel arrived while the pidfile was still published. Anyone who
    signalled us did so under the lock, so after taking it the signal is already pending.
    """
    with locked(paths):
        if _pidfile_pid(paths) == pid:  # it's our own pid
            paths.pidfile.unlink()
        pending = signal.sigpending()
    for sig in (STOP, CANCEL):
        signal.signal(sig, signal.SIG_IGN)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, SESSION_SIGNALS)
    return bool(pending & {CANCEL, signal.SIGTERM, signal.SIGINT})


def run_session(
    paths: Paths,
    engine_factory: Callable[[], engines.Engine],
    max_seconds: float,
    recorder_factory: Callable[[Path], Recorder] = Recorder,
    copy: Callable[[str], None] = copy_to_clipboard,
    save: Callable[[str, Path, str | None], None] = lambda text, wav, error: None,
    postprocess: Callable[[str], str] = lambda text: text,
    keep_audio: bool = True,
) -> str:
    """Run one recording session and return how it ended."""
    pid = os.getpid()
    tag = f"dictate-{pid}"
    wav = paths.wav(pid)
    _keep_orphan_recordings(paths)
    # Children inherit the signal mask, so the recorder must start before signals are blocked
    # (it stops on SIGINT). Nobody signals us until the pidfile exists.
    recorder = recorder_factory(wav)
    recorder.start()
    released = False
    loader = None
    try:
        signal.pthread_sigmask(signal.SIG_BLOCK, SESSION_SIGNALS)
        _write_pidfile(paths, pid)
        loader = _Loader(engine_factory)
        loader.start()
        notify("Recording…", "Press again to stop", timeout_ms=0, tag=tag)

        signo = _wait_for_signal(recorder, max_seconds)
        late_cancel = _release(paths, pid)
        released = True
        cancelled = signo not in (None, STOP) or late_cancel

        try:
            recorder.stop()
        except RecordingError as exc:
            if cancelled:
                return "cancelled"
            kept = ""
            if wav.exists() and wav.stat().st_size > WAV_HEADER:  # it recorded something
                kept = "\n" + _keep_audio(save, wav, f"recording: {exc}", pid, tag)
            notify(
                "Dictation failed", f"recording: {exc}; see {paths.log}{kept}", "critical", tag=tag
            )
            return "failed"

        if cancelled:
            notify("Dictation cancelled", timeout_ms=1500, tag=tag)
            return "cancelled"

        detail = "Max length reached" if signo is None else ""
        notify("Transcribing…", detail, timeout_ms=0, tag=tag)
        loader.join()
        try:
            if loader.engine is None:
                raise RuntimeError(f"model: {loader.error}")
            text = loader.engine.transcribe(wav)
        except Exception as exc:
            # Keep the audio so the dictation can be re-transcribed later.
            error = str(exc) or type(exc).__name__
            notify(
                "Dictation failed",
                f"{error}\n{_keep_audio(save, wav, error, pid, tag)}",
                "critical",
                tag=tag,
            )
            return "failed"
        try:
            text = postprocess(text)
        except Exception as exc:  # a bad replacement rule must not cost the transcript
            print(f"postprocess: {exc}", file=sys.stderr)
        if not text:
            notify("No speech detected", timeout_ms=2000, tag=tag)
            return "empty"
        if not _save(save, text, wav, None, tag) and keep_audio:
            _rescue(wav, pid)
        try:
            copy(text)
        except Exception as exc:
            notify("Clipboard failed", f"{exc}\n\n{text}", "critical", tag=tag)
            return "failed"
        notify("Copied", preview(text), timeout_ms=4000, tag=tag)
        return "copied"
    except Exception as exc:
        notify("Dictation failed", str(exc), "critical", tag=tag)
        raise
    finally:
        if loader is not None and not loader.is_alive() and loader.engine is not None:
            engines.close(loader.engine)
        if recorder.alive():
            recorder.stop()
        if not released:
            _release(paths, pid)
        wav.unlink(missing_ok=True)


def _save(save, text: str, wav: Path, error: str | None, tag: str) -> bool:
    try:
        save(text, wav, error)
    except Exception as exc:
        print(f"history: {exc}", file=sys.stderr)
        notify("History not saved", str(exc), tag=f"{tag}-history")
        return False
    return True


def _keep_audio(save, wav: Path, error: str, pid: int, tag: str) -> str:
    """Put a failed dictation's audio in history, or anywhere it survives."""
    if _save(save, "", wav, error, tag):
        return "Audio kept in history."
    return _rescue(wav, pid)


def _rescue(wav: Path, pid: int) -> str:
    """Move a recording that history could not take somewhere it survives a logout."""
    if not wav.exists():
        return "Audio moved to history, but its entry was not written."
    name = f"failed-{time.strftime('%Y%m%d-%H%M%S')}-{pid}.wav"
    data = os.environ.get("XDG_DATA_HOME", "")
    base = Path(data) if data.startswith("/") else Path.home() / ".local/share"
    with suppress(OSError):  # then the loop falls back to the runtime dir
        (base / "dictate").mkdir(mode=0o700, parents=True, exist_ok=True)
    rescue_dir = base / "dictate" / "failed"
    # Not named recording-*.wav, so orphan cleanup leaves it alone either way.
    for target in (rescue_dir / name, wav.with_name(name)):
        try:
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            return f"Audio kept at {shutil.move(wav, target)}"
        except OSError:
            continue
    return "Audio could not be kept."


def _keep_orphan_recordings(paths: Paths) -> None:
    """A session killed outright leaves its recording behind: keep any audio, drop the rest."""
    for wav in paths.root.glob("recording-*.wav"):
        pid = wav.stem.removeprefix("recording-")
        if pid.isdigit() and _is_session(int(pid)):
            continue
        try:
            size = wav.stat().st_size
        except FileNotFoundError:  # a session that was just finishing took it
            continue
        if size > WAV_HEADER and pid.isdigit():  # ours, and the pid keeps names unique
            kept = _rescue(wav, int(pid))
            notify("Recording from a crashed dictation", kept, tag="dictate-orphan")
        else:
            wav.unlink(missing_ok=True)
