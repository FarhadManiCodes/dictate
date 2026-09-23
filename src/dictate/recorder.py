import ctypes
import signal
import subprocess
from pathlib import Path

PR_SET_PDEATHSIG = 1


class RecordingError(RuntimeError):
    pass


def _stop_with_parent() -> None:
    # SIGINT rather than SIGKILL so pw-record still finalizes the WAV header.
    ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGINT)


class Recorder:
    """Records 16 kHz mono 16-bit WAV from the default PipeWire source.

    pw-record's stderr goes to our own stderr, which is the session log.
    """

    def __init__(self, path: Path):
        self.path = path
        self._proc: subprocess.Popen | None = None

    def start(self) -> None:
        self._proc = subprocess.Popen(
            ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16", str(self.path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            preexec_fn=_stop_with_parent,
        )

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
            raise RecordingError(f"pw-record exited early (status {self._proc.returncode})")
        self._proc.send_signal(signal.SIGINT)
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        if not self.path.exists():
            raise RecordingError("pw-record produced no file")
        return self.path
