import argparse
import json
import sys
import time
import wave
from importlib.util import find_spec
from pathlib import Path

from dictate import config, engines, history, session
from dictate.desktop import notify


def load_config(profile: str | None = None) -> config.Config:
    cfg = config.load()
    if profile is None:
        return cfg
    if profile not in cfg.profiles:
        raise config.ConfigError(f"unknown profile {profile!r}; choose from {sorted(cfg.profiles)}")
    if cfg.profiles[profile]["engine"].startswith("hf-") and not find_spec("transformers"):
        raise config.ConfigError(f"profile {profile!r} needs `uv sync --group bench`")
    return cfg


def load_engine(cfg: config.Config, profile: str) -> engines.Engine:
    options = dict(cfg.profiles[profile])
    return engines.load(options.pop("engine"), **options)


def paths() -> session.Paths:
    return session.Paths(session.runtime_dir())


def cmd_transcribe(args: argparse.Namespace) -> int:
    cfg = load_config(args.profile)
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


def cmd_toggle(args: argparse.Namespace) -> int:
    # Stopping a running session must never depend on the config being valid.
    if session.status(paths()) is None:
        load_config(args.profile)
    result = session.toggle(paths(), args.profile)
    print(result)
    return 1 if result == "failed" else 0


def cmd_cancel(args: argparse.Namespace) -> int:
    if session.cancel(paths()):
        print("cancelled")
        return 0
    print("no active session")
    return 1


def cmd_status(args: argparse.Namespace) -> int:
    pid = session.status(paths())
    print(f"recording (pid {pid})" if pid else "idle")
    return 0


def cmd_history(args: argparse.Namespace) -> int:
    cfg = load_config()
    for entry in history.recent(cfg.history_dir, args.count):
        if "error" in entry:
            audio = f"; audio {entry['audio']}" if "audio" in entry else ""
            print(f"[{entry['time']}] (failed: {entry['error']}{audio})")
        else:
            print(f"[{entry['time']}] {entry['text']}")
    return 0


def cmd_session(args: argparse.Namespace) -> int:
    cfg = load_config(args.profile)

    def save(text: str, wav: Path, error: str | None) -> None:
        # A failed transcription keeps its audio even with keep_audio off.
        keep = cfg.keep_audio or error is not None
        history.save(cfg.history_dir, text, wav if keep else None, args.profile, error=error)

    result = session.run_session(
        paths(), lambda: load_engine(cfg, args.profile), cfg.max_seconds, save=save
    )
    print(result, flush=True)
    return 1 if result == "failed" else 0


SHORTLIST = ["parakeet-v2", "parakeet-v3", "granite-ctc", "qwen3-asr"]


def cmd_bench(args: argparse.Namespace) -> int:
    from dictate import bench

    profiles = args.profile or SHORTLIST
    cfg = load_config()
    for name in [*profiles, *([args.draft_refs] if args.draft_refs else [])]:
        load_config(name)
    clips = bench.load_clips(args.folder)
    if not clips:
        print(f"dictate: no .wav files in {args.folder}", file=sys.stderr)
        return 1

    if args.draft_refs:
        missing = [c for c in clips if c.reference is None]
        engine = load_engine(cfg, args.draft_refs)
        for clip in missing:
            clip.wav.with_suffix(".txt").write_text(engine.transcribe(clip.wav) + "\n")
            print(f"drafted {clip.wav.with_suffix('.txt').name}")
        print(f"{len(missing)} drafts written; correct them, then run bench without --draft-refs")
        return 0

    summaries = []
    details = {}
    for name in profiles:
        print(f"running {name}…", file=sys.stderr, flush=True)
        result = bench.run(name, lambda name=name: load_engine(cfg, name), clips)
        summaries.append(bench.summarize(result, clips))
        details[name] = result.outputs
    print(bench.table(summaries))
    for s in summaries:
        for clip, text in s["hallucinations"].items():
            print(f"hallucination: {s['profile']} on {clip}: {text!r}")
    out = args.folder / "bench-results.json"
    out.write_text(json.dumps({"summary": summaries, "outputs": details}, indent=2) + "\n")
    print(f"per-clip outputs: {out}", file=sys.stderr)
    return 0


def non_negative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dictate")
    sub = parser.add_subparsers(
        dest="command", required=True, metavar="{toggle,cancel,status,history,transcribe,bench}"
    )

    def add(name: str, func, help: str | None = None, profile: bool = False):
        p = sub.add_parser(name, help=help) if help else sub.add_parser(name)
        if profile:
            p.add_argument("--profile", default="en")
        p.set_defaults(func=func)
        return p

    p = add("transcribe", cmd_transcribe, "transcribe a WAV file and print the text", True)
    p.add_argument("file", type=Path)
    p.add_argument("--timing", action="store_true", help="report load and transcribe times")
    add("toggle", cmd_toggle, "start recording, or stop and copy the transcript", True)
    add("cancel", cmd_cancel, "discard the current recording")
    add("status", cmd_status, "show whether a recording is in progress")
    p = add("history", cmd_history, "print recent transcripts")
    p.add_argument("-n", "--count", type=non_negative, default=5)
    p = add("bench", cmd_bench, "compare profiles on a folder of WAV + TXT reference files")
    p.add_argument("folder", type=Path)
    p.add_argument("--profile", action="append", help=f"repeatable; default {SHORTLIST}")
    p.add_argument("--draft-refs", metavar="PROFILE", help="write missing .txt drafts and exit")
    add("_session", cmd_session, profile=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except config.ConfigError as exc:
        notify("Dictation config error", str(exc), "critical")
        print(f"dictate: {exc}", file=sys.stderr)
        return 2
