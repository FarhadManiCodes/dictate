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
        target=lambda: result.update(silent=record.record(wav, 60, os.getppid(), open_stream))
    )
    thread.start()
    deadline = time.monotonic() + 5
    while not streams and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(stop_after)
    record._stop(signal.SIGINT, None)
    thread.join(timeout=5)
    assert not thread.is_alive(), "recording did not stop"
    return result["silent"], streams[0]


def test_stop_writes_everything_delivered(tmp_path):
    silent, stream = run_in_thread(tmp_path / "a.wav", 0.2, blocks=5)
    assert not silent
    assert frames(tmp_path / "a.wav") == 5 * record.BLOCK


def test_all_zero_audio_is_reported(tmp_path):
    silent, _ = run_in_thread(tmp_path / "a.wav", 0.3, block=bytes(len(SOUND)), blocks=6)
    assert silent


def test_a_quick_double_press_is_not_called_silent(tmp_path):
    silent, _ = run_in_thread(tmp_path / "a.wav", 0.1, block=bytes(len(SOUND)), blocks=2)
    assert not silent


def test_a_stalled_device_still_stops(tmp_path):
    silent, _ = run_in_thread(tmp_path / "a.wav", 0.2, stall=True)
    assert not silent
    assert frames(tmp_path / "a.wav") == 0


def test_time_limit_and_parent_exit_end_recording(tmp_path):
    open_stream = lambda cb: FakeStream(cb, stall=True)  # noqa: E731
    record.record(tmp_path / "a.wav", 0, os.getppid(), open_stream)
    record.record(tmp_path / "b.wav", 60, -1, open_stream)


# The real process, with a stand-in sounddevice first on the path.
STUB = textwrap.dedent("""
    import os, threading, time
    SILENT = os.environ.get("FAKE_SILENT") == "1"
    if "FAKE_IMPORT_MARKER" in os.environ:  # announce the import, then take a while
        open(os.environ["FAKE_IMPORT_MARKER"], "w").close()
        time.sleep(2)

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


def wait_for_audio(path, seconds, timeout=15.0):
    """Wait until the recorder has written `seconds` of audio: slow CI startup varies."""
    needed = 44 + int(seconds * record.SAMPLE_RATE) * 2  # WAV header + 16-bit samples
    deadline = time.monotonic() + timeout
    while not (path.exists() and path.stat().st_size >= needed):
        assert time.monotonic() < deadline, "recorder wrote too little audio"
        time.sleep(0.02)


def test_mac_recorder_process_records_and_stops(tmp_path, fake_sounddevice):
    rec = recorder.Recorder(tmp_path / "a.wav", max_seconds=30)
    rec.start()
    assert rec.alive()
    wait_for_audio(tmp_path / "a.wav", 0.3)
    assert frames(rec.stop()) > 0


def test_mac_recorder_reports_a_silent_microphone(tmp_path, fake_sounddevice, monkeypatch):
    monkeypatch.setenv("FAKE_SILENT", "1")
    rec = recorder.Recorder(tmp_path / "a.wav", max_seconds=30)
    rec.start()
    wait_for_audio(tmp_path / "a.wav", 2 * record.MIN_SILENT_SECONDS)
    with pytest.raises(recorder.RecordingError, match="Microphone"):
        rec.stop()
    assert not (tmp_path / "a.wav").exists()  # only zeros: not kept


def test_mac_recorder_reaching_its_own_limit_is_not_a_failure(tmp_path, fake_sounddevice):
    rec = recorder.Recorder(tmp_path / "a.wav", max_seconds=0.2)
    rec.start()
    rec._proc.wait(timeout=5)
    assert frames(rec.stop()) > 0


def test_stop_during_the_sounddevice_import_still_finalizes(
    tmp_path, fake_sounddevice, monkeypatch
):
    marker = tmp_path / "importing"
    monkeypatch.setenv("FAKE_IMPORT_MARKER", str(marker))
    proc = subprocess.Popen(
        [sys.executable, "-P", "-m", "dictate.record", str(tmp_path / "a.wav")],
        stdout=subprocess.PIPE,
    )
    deadline = time.monotonic() + 10
    while not marker.exists():
        assert time.monotonic() < deadline, "sounddevice was never imported"
        time.sleep(0.01)
    proc.send_signal(signal.SIGINT)
    proc.wait(timeout=10)
    proc.stdout.close()
    assert proc.returncode == 0  # nothing recorded: not a silent microphone
    assert frames(tmp_path / "a.wav") == 0
