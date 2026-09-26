import ctypes
import os
import select
import signal
import subprocess
import sys
from pathlib import Path

PR_SET_PDEATHSIG = 1
READY_TIMEOUT = 3.0


class RecordingError(RuntimeError):
    pass


def _stop_with_parent() -> None:
    # SIGINT rather than SIGKILL so pw-record still finalizes the WAV header.
    ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGINT)


class Recorder:
    """Records 16 kHz mono 16-bit WAV from the default microphone.

    pw-record on Linux; on macOS the `dictate.record` process, which also enforces
    max_seconds and stops when we exit. Its stderr goes to our own, the session log.
    """

    def __init__(self, path: Path, max_seconds: float = 3600):
        self.path = path
        self.max_seconds = max_seconds
        self._proc: subprocess.Popen | None = None

    def start(self) -> None:
        if sys.platform == "darwin":
            self._start_mac()
            return
        self._proc = subprocess.Popen(
            ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16", str(self.path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            preexec_fn=_stop_with_parent,
        )

    def _start_mac(self) -> None:
        self._proc = subprocess.Popen(
            [
                sys.executable, "-P", "-m", "dictate.record", str(self.path),
                "--max-seconds", str(self.max_seconds), "--parent", str(os.getpid()),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
        )  # fmt: skip
        # Return once the microphone is open, so "Recording…" doesn't clip the first words.
        # A recorder that fails exits instead, which the session sees through alive().
        select.select([self._proc.stdout], [], [], READY_TIMEOUT)

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def stop(self) -> Path:
        """Stop recording and return the WAV path.

        pw-record finalizes the header on SIGINT but exits 1, so the file is checked
        rather than the exit status. Exiting before being asked to is a failure.
        """
        if self._proc is None:
            raise RecordingError("recorder was never started")
        if not self.alive():
            raise RecordingError(f"recorder exited early (status {self._proc.returncode})")
        self._proc.send_signal(signal.SIGINT)
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        if self._proc.stdout:
            self._proc.stdout.close()
        if not self.path.exists():
            raise RecordingError("recorder produced no file")
        return self.path
