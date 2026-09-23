import argparse
import sys
import time
import wave
from pathlib import Path

from dictate import engines, session

PROFILES = {"en": {"engine": "onnx-asr", "model": "nemo-parakeet-tdt-0.6b-v2"}}
MAX_SECONDS = 600


def load_engine(profile: str) -> engines.Engine:
    options = dict(PROFILES[profile])
    return engines.load(options.pop("engine"), **options)


def cmd_transcribe(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    engine = load_engine(args.profile)
    t1 = time.perf_counter()
    try:
        text = engine.transcribe(args.file)
    except (OSError, ValueError, wave.Error) as exc:
        print(f"dictate: {args.file}: {exc}", file=sys.stderr)
        return 1
    t2 = time.perf_counter()
    print(text)
    if args.timing:
        print(f"load {t1 - t0:.2f}s, transcribe {t2 - t1:.2f}s", file=sys.stderr)
    return 0


def cmd_toggle(args: argparse.Namespace) -> int:
    result = session.toggle(session.Paths(session.runtime_dir()), args.profile)
    print(result)
    return 1 if result == "failed" else 0


def cmd_cancel(args: argparse.Namespace) -> int:
    if session.cancel(session.Paths(session.runtime_dir())):
        print("cancelled")
        return 0
    print("no active session")
    return 1


def cmd_status(args: argparse.Namespace) -> int:
    pid = session.status(session.Paths(session.runtime_dir()))
    print(f"recording (pid {pid})" if pid else "idle")
    return 0


def cmd_session(args: argparse.Namespace) -> int:
    result = session.run_session(
        session.Paths(session.runtime_dir()),
        lambda: load_engine(args.profile),
        MAX_SECONDS,
    )
    print(result)
    return 0 if result != "failed" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dictate")
    sub = parser.add_subparsers(
        dest="command", required=True, metavar="{transcribe,toggle,cancel,status}"
    )

    def add(name: str, func, help: str | None = None, profile: bool = False):
        p = sub.add_parser(name, help=help) if help else sub.add_parser(name)
        if profile:
            p.add_argument("--profile", default="en", choices=sorted(PROFILES))
        p.set_defaults(func=func)
        return p

    p = add("transcribe", cmd_transcribe, "transcribe a WAV file and print the text", True)
    p.add_argument("file", type=Path)
    p.add_argument("--timing", action="store_true", help="report load and transcribe times")
    add("toggle", cmd_toggle, "start recording, or stop and copy the transcript", True)
    add("cancel", cmd_cancel, "discard the current recording")
    add("status", cmd_status, "show whether a recording is in progress")
    add("_session", cmd_session, profile=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
