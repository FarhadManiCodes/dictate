import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
import wave

import pytest

from dictate import record, recorder

SOUND = b"\x01\x00" * record.BLOCK


class FakeStream:
    """Delivers `block` from its own thread, like PortAudio's callback."""

    def __init__(self, callback, block=SOUND, blocks=None, stall=False):
        self.callback, self.block, self.blocks, self.stall = callback, block, blocks, stall
        self.sent = 0
        self._done = threading.Event()

    def _run(self):
        while not self._done.is_set() and not self.stall:
            if self.blocks is not None and self.sent >= self.blocks:
                break
            self.callback(self.block, record.BLOCK, None, None)
            self.sent += 1
            time.sleep(0.01)

    def __enter__(self):
        self._thread = threading.Thread(target=self._run)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._done.set()
        self._thread.join()
        return False


@pytest.fixture(autouse=True)
def stop_flag(monkeypatch):
    monkeypatch.setattr(record, "_stopping", False)


def frames(path):
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        return w.getnframes()


def run_in_thread(wav, stop_after, **stream_args):
    streams = []

    def open_stream(callback):
        streams.append(FakeStream(callback, **stream_args))
        return streams[0]

    result = {}
    thread = threading.Thread(
        target=lambda: result.update(heard=record.record(wav, 60, os.getppid(), open_stream))
    )
    thread.start()
    time.sleep(stop_after)
    record._stop(signal.SIGINT, None)
    thread.join(timeout=5)
    assert not thread.is_alive(), "recording did not stop"
    return result["heard"], streams[0]


def test_stop_writes_everything_delivered(tmp_path):
    heard, stream = run_in_thread(tmp_path / "a.wav", 0.2, blocks=5)
    assert heard
    assert frames(tmp_path / "a.wav") == 5 * record.BLOCK


def test_all_zero_audio_is_reported(tmp_path):
    heard, _ = run_in_thread(tmp_path / "a.wav", 0.2, block=bytes(len(SOUND)), blocks=3)
    assert not heard


def test_a_stalled_device_still_stops(tmp_path):
    heard, _ = run_in_thread(tmp_path / "a.wav", 0.2, stall=True)
    assert not heard
    assert frames(tmp_path / "a.wav") == 0


def test_time_limit_and_parent_exit_end_recording(tmp_path):
    open_stream = lambda cb: FakeStream(cb, stall=True)  # noqa: E731
    record.record(tmp_path / "a.wav", 0, os.getppid(), open_stream)
    record.record(tmp_path / "b.wav", 60, -1, open_stream)


# The real process, with a stand-in sounddevice first on the path.
STUB = textwrap.dedent("""
    import os, threading, time
    SILENT = os.environ.get("FAKE_SILENT") == "1"
    time.sleep(float(os.environ.get("FAKE_IMPORT_SECONDS", "0")))

    class RawInputStream:
        def __init__(self, callback, blocksize, **kwargs):
            self.callback, self.blocksize = callback, blocksize
            self.done = threading.Event()
        def _run(self):
            while not self.done.is_set():
                block = bytes(2 * self.blocksize) if SILENT else b"\\x01\\x00" * self.blocksize
                self.callback(block, self.blocksize, None, None)
                time.sleep(0.02)
        def __enter__(self):
            self.thread = threading.Thread(target=self._run)
            self.thread.start()
            return self
        def __exit__(self, *exc):
            self.done.set()
            self.thread.join()
""")


@pytest.fixture
def fake_sounddevice(tmp_path, monkeypatch):
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "sounddevice.py").write_text(STUB)
    src = os.path.dirname(os.path.dirname(record.__file__))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(stub), src]))
    monkeypatch.setattr(recorder.sys, "platform", "darwin")


def test_mac_recorder_process_records_and_stops(tmp_path, fake_sounddevice):
    rec = recorder.Recorder(tmp_path / "a.wav", max_seconds=30)
    rec.start()
    assert rec.alive()
    time.sleep(0.3)
    assert frames(rec.stop()) > 0


def test_mac_recorder_reports_a_silent_microphone(tmp_path, fake_sounddevice, monkeypatch):
    monkeypatch.setenv("FAKE_SILENT", "1")
    rec = recorder.Recorder(tmp_path / "a.wav", max_seconds=30)
    rec.start()
    time.sleep(0.2)
    with pytest.raises(recorder.RecordingError, match="Microphone"):
        rec.stop()


def test_mac_recorder_reaching_its_own_limit_is_not_a_failure(tmp_path, fake_sounddevice):
    rec = recorder.Recorder(tmp_path / "a.wav", max_seconds=0.2)
    rec.start()
    rec._proc.wait(timeout=5)
    assert frames(rec.stop()) > 0


def test_stop_during_the_sounddevice_import_still_finalizes(
    tmp_path, fake_sounddevice, monkeypatch
):
    monkeypatch.setenv("FAKE_IMPORT_SECONDS", "1")
    proc = subprocess.Popen(
        [sys.executable, "-P", "-m", "dictate.record", str(tmp_path / "a.wav")],
        stdout=subprocess.PIPE,
    )
    time.sleep(0.5)  # Python is up; sounddevice is still importing
    proc.send_signal(signal.SIGINT)
    proc.wait(timeout=5)
    proc.stdout.close()
    assert proc.returncode == record.SILENT  # stopped before any audio arrived
    assert frames(tmp_path / "a.wav") == 0
