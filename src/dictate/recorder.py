import signal
import subprocess
from pathlib import Path


class RecordingError(RuntimeError):
    pass


class Recorder:
    """Records 16 kHz mono 16-bit WAV from the default PipeWire source."""

    def __init__(self, path: Path):
        self.path = path
        self._proc: subprocess.Popen | None = None

    def start(self) -> None:
        self._proc = subprocess.Popen(
            ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16", str(self.path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )

    def stop(self) -> Path:
        """Stop recording and return the WAV path.

        pw-record finalizes the header on SIGINT but exits 1, so the file is checked
        rather than the exit status.
        """
        if self._proc is None:
            raise RecordingError("recorder was never started")
        if self._proc.poll() is None:
            self._proc.send_signal(signal.SIGINT)
        try:
            _, stderr = self._proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            _, stderr = self._proc.communicate()
        if not self.path.exists():
            raise RecordingError((stderr or "").strip() or "pw-record produced no file")
        return self.path
