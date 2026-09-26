"""Record the default microphone to a 16 kHz mono 16-bit WAV (the macOS recorder).

Runs as its own process, like pw-record on Linux: `python -m dictate.record OUT`. It prints
"ready" once the microphone is open, and finalizes the file on SIGINT or SIGTERM, at the
time limit, or when the process that started it exits, so a crash can't leave the mic on.
Exits with SILENT if the microphone delivered only zeros, which is what macOS does without
microphone permission.
"""

import argparse
import os
import queue
import signal
import sys
import time
import wave
from pathlib import Path

SAMPLE_RATE = 16000
BLOCK = SAMPLE_RATE // 10  # 0.1 s: how quickly a stop request is noticed
SILENT = 3

_stopping = False


def _stop(signo, frame) -> None:
    global _stopping
    _stopping = True


def record(path: Path, max_seconds: float, parent: int, open_stream) -> bool:
    """Record until stopped; return whether any non-zero sample arrived.

    `open_stream(callback)` returns a context manager that calls `callback(data, frames,
    time, status)` from its own thread. The main loop never blocks on the device, so a
    stalled microphone can't stop it from noticing a stop request.
    """
    blocks: queue.Queue[bytes] = queue.Queue()
    overflows = 0

    def callback(data, frames, when, status) -> None:
        nonlocal overflows
        if status:
            overflows += 1
        blocks.put(bytes(data))

    heard = False
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)

        def drain(wait: float | None) -> None:
            """Write what has arrived, first waiting up to `wait` seconds for a block."""
            nonlocal heard
            try:
                data = blocks.get(timeout=wait) if wait else blocks.get_nowait()
                while True:
                    heard = heard or any(data)
                    out.writeframes(data)
                    data = blocks.get_nowait()
            except queue.Empty:
                pass

        if _stopping:  # stopped while starting up: don't open the mic at all
            return False
        with open_stream(callback):
            print("ready", flush=True)
            deadline = time.monotonic() + max_seconds
            while not _stopping and time.monotonic() < deadline and os.getppid() == parent:
                drain(0.1)
        drain(None)
    if overflows:
        print(f"record: {overflows} input overflows; some audio was dropped", file=sys.stderr)
    return heard


def main(argv: list[str] | None = None) -> int:
    # First, so a stop during the slow sounddevice import still finalizes a file.
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _stop)
    parser = argparse.ArgumentParser(prog="python -m dictate.record")
    parser.add_argument("path", type=Path)
    parser.add_argument("--max-seconds", type=float, default=3600)
    parser.add_argument("--parent", type=int, default=os.getppid())
    args = parser.parse_args(argv)
    try:
        import sounddevice

        def open_stream(callback):
            return sounddevice.RawInputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=BLOCK,
                callback=callback,
            )  # fmt: skip

        heard = record(args.path, args.max_seconds, args.parent, open_stream)
    except Exception as exc:  # e.g. no input device
        print(f"record: {exc}", file=sys.stderr)
        return 1
    return 0 if heard else SILENT


if __name__ == "__main__":
    sys.exit(main())
