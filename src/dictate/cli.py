import argparse
import time
from pathlib import Path

from dictate import engines


def cmd_transcribe(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    engine = engines.load("onnx-asr")
    t1 = time.perf_counter()
    text = engine.transcribe(args.file)
    t2 = time.perf_counter()
    print(text)
    if args.timing:
        print(f"load {t1 - t0:.2f}s, transcribe {t2 - t1:.2f}s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dictate")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("transcribe", help="transcribe a WAV file and print the text")
    p.add_argument("file", type=Path)
    p.add_argument("--timing", action="store_true", help="report load and transcribe times")
    p.set_defaults(func=cmd_transcribe)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
