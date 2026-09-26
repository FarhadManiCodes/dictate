"""Record the default microphone to a 16 kHz mono 16-bit WAV (the macOS recorder).

Runs as its own process, like pw-record on Linux: `python -m dictate.record OUT`. It prints
"ready" once the microphone is open, and finalizes the file on SIGINT or SIGTERM, at the
time limit, or when the process that started it exits, so a crash can't leave the mic on.
"""

import argparse
import os
import signal
import sys
import time
import wave
from pathlib import Path

SAMPLE_RATE = 16000
BLOCK = SAMPLE_RATE // 10  # 0.1 s: how quickly a stop request is noticed


def record(path: Path, max_seconds: float, parent: int, open_stream) -> None:
    stopping = False

    def stop(signo, frame):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        with open_stream() as stream:
            print("ready", flush=True)
            deadline = time.monotonic() + max_seconds
            while not stopping and time.monotonic() < deadline and os.getppid() == parent:
                data, _overflowed = stream.read(BLOCK)
                out.writeframes(bytes(data))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dictate.record")
    parser.add_argument("path", type=Path)
    parser.add_argument("--max-seconds", type=float, default=3600)
    parser.add_argument("--parent", type=int, default=os.getppid())
    args = parser.parse_args(argv)
    import sounddevice

    def open_stream():
        return sounddevice.RawInputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=BLOCK
        )

    try:
        record(args.path, args.max_seconds, args.parent, open_stream)
    except Exception as exc:  # e.g. no input device
        print(f"record: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
