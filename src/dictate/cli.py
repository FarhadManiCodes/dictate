import argparse
import sys
import time
import wave
from pathlib import Path

from dictate import config, engines, history, session
from dictate.desktop import notify


def load_engine(cfg: config.Config, profile: str) -> engines.Engine:
    options = dict(cfg.profiles[profile])
    return engines.load(options.pop("engine"), **options)


def paths() -> session.Paths:
    return session.Paths(session.runtime_dir())


def cmd_transcribe(args: argparse.Namespace, cfg: config.Config) -> int:
    t0 = time.perf_counter()
    engine = load_engine(cfg, args.profile)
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


def cmd_toggle(args: argparse.Namespace, cfg: config.Config) -> int:
    result = session.toggle(paths(), args.profile)
    print(result)
    return 1 if result == "failed" else 0


def cmd_cancel(args: argparse.Namespace, cfg: config.Config) -> int:
    if session.cancel(paths()):
        print("cancelled")
        return 0
    print("no active session")
    return 1


def cmd_status(args: argparse.Namespace, cfg: config.Config) -> int:
    pid = session.status(paths())
    print(f"recording (pid {pid})" if pid else "idle")
    return 0


def cmd_history(args: argparse.Namespace, cfg: config.Config) -> int:
    for entry in history.recent(cfg.history_dir, args.count):
        print(f"[{entry['time']}] {entry['text']}")
    return 0


def cmd_session(args: argparse.Namespace, cfg: config.Config) -> int:
    def save(text: str, wav: Path) -> None:
        history.save(cfg.history_dir, text, wav if cfg.keep_audio else None, args.profile)

    result = session.run_session(
        paths(), lambda: load_engine(cfg, args.profile), cfg.max_seconds, save=save
    )
    print(result, flush=True)
    return 1 if result == "failed" else 0


def build_parser(cfg: config.Config) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dictate")
    sub = parser.add_subparsers(
        dest="command", required=True, metavar="{transcribe,toggle,cancel,status,history}"
    )

    def add(name: str, func, help: str | None = None, profile: bool = False):
        p = sub.add_parser(name, help=help) if help else sub.add_parser(name)
        if profile:
            p.add_argument("--profile", default="en", choices=sorted(cfg.profiles))
        p.set_defaults(func=func)
        return p

    p = add("transcribe", cmd_transcribe, "transcribe a WAV file and print the text", True)
    p.add_argument("file", type=Path)
    p.add_argument("--timing", action="store_true", help="report load and transcribe times")
    add("toggle", cmd_toggle, "start recording, or stop and copy the transcript", True)
    add("cancel", cmd_cancel, "discard the current recording")
    add("status", cmd_status, "show whether a recording is in progress")
    p = add("history", cmd_history, "print recent transcripts")
    p.add_argument("-n", "--count", type=int, default=5)
    add("_session", cmd_session, profile=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        cfg = config.load()
    except config.ConfigError as exc:
        notify("Dictation config error", str(exc), "critical")
        print(f"dictate: {exc}", file=sys.stderr)
        return 2
    args = build_parser(cfg).parse_args(argv)
    return args.func(args, cfg)
