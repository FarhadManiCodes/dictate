import os
import signal
import wave

import pytest

from dictate import record


class FakeStream:
    """Hands out blocks of silence; `on_read(n)` runs before block n is returned."""

    def __init__(self, on_read=lambda n: None):
        self.reads = 0
        self.on_read = on_read

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, frames):
        self.reads += 1
        self.on_read(self.reads)
        return bytes(2 * frames), False


@pytest.fixture(autouse=True)
def restore_handlers():
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)


def frames(path):
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        return w.getnframes()


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_signal_finishes_the_file(tmp_path, capsys, sig):
    def stop_on_third(n):
        if n == 3:
            os.kill(os.getpid(), sig)

    stream = FakeStream(stop_on_third)
    wav = tmp_path / "out.wav"
    record.record(wav, 60, os.getppid(), lambda: stream)
    assert stream.reads == 3
    assert frames(wav) == 3 * record.BLOCK
    assert capsys.readouterr().out == "ready\n"


def test_time_limit_ends_recording(tmp_path):
    wav = tmp_path / "out.wav"
    record.record(wav, 0, os.getppid(), FakeStream)
    assert frames(wav) == 0


def test_parent_exit_ends_recording(tmp_path):
    stream = FakeStream()
    wav = tmp_path / "out.wav"
    record.record(wav, 60, parent=-1, open_stream=lambda: stream)
    assert stream.reads == 0
    assert frames(wav) == 0
