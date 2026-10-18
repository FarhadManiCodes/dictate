import argparse
import importlib
import importlib.metadata
import json
import os
import shutil
import sys
import time
import urllib.error
import wave
from importlib.util import find_spec
from pathlib import Path

from dictate import config, engines, history, session
from dictate.desktop import notify
from dictate.recorder import Recorder
from dictate.text import apply_replacements

LLAMA_HINT = (
    "run install-mac.sh" if sys.platform == "darwin" else "Arch: pacman -S llama-cpp ggml-vulkan"
)


def load_config(profile: str | None = None) -> config.Config:
    cfg = config.load()
    if profile is None:
        return cfg
    if profile not in cfg.profiles:
        raise config.ConfigError(f"unknown profile {profile!r}; choose from {sorted(cfg.profiles)}")
    engine = cfg.profiles[profile]["engine"]
    module, group = {
        "onnx-asr": ("onnx_asr", "bench"),
        "hf-ctc": ("transformers", "bench-hf"),
        "hf-qwen3": ("transformers", "bench-hf"),
        "transcribe-cpp": ("transcribe_cpp", "bench"),
    }.get(engine, (None, None))
    if module and not find_spec(module):
        raise config.ConfigError(f"profile {profile!r} needs `uv sync --group {group}`")
    # Checked here so toggle refuses before recording rather than failing at stop.
    if engine == "llama-cpp" and not shutil.which("llama-server"):
        raise config.ConfigError(f"profile {profile!r} needs llama-server ({LLAMA_HINT})")
    return cfg


def effective_options(cfg: config.Config, profile: str) -> dict:
    """The profile plus global hotwords where the engine takes them.

    A profile-level `hotwords` (even "") overrides the global list.
    """
    options = dict(cfg.profiles[profile])
    if cfg.hotwords and "hotwords" in engines.ENGINE_OPTIONS[options["engine"]]:
        options.setdefault("hotwords", ", ".join(cfg.hotwords))
    return options


def load_engine(cfg: config.Config, profile: str) -> engines.Engine:
    options = effective_options(cfg, profile)
    return engines.load(options.pop("engine"), **options)


def paths() -> session.Paths:
    return session.Paths(session.runtime_dir())


def cmd_transcribe(args: argparse.Namespace) -> int:
    cfg = load_config(args.profile)
    t0 = time.perf_counter()
    try:
        engine = load_engine(cfg, args.profile)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"dictate: could not load {args.profile!r}: {exc}", file=sys.stderr)
        return 1
    t1 = time.perf_counter()
    try:
        text = apply_replacements(engine.transcribe(args.file), cfg.replacements)
    except (urllib.error.URLError, RuntimeError) as exc:
        print(f"dictate: transcription failed: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, wave.Error) as exc:
        print(f"dictate: {args.file}: {exc}", file=sys.stderr)
        return 1
    finally:
        engines.close(engine)
    t2 = time.perf_counter()
    print(text)
    if args.timing:
        print(f"load {t1 - t0:.2f}s, transcribe {t2 - t1:.2f}s", file=sys.stderr)
    return 0


def cmd_toggle(args: argparse.Namespace) -> int:
    # Stopping a running session must never depend on the config being valid.
    result = session.toggle(paths(), args.profile, before_start=lambda: load_config(args.profile))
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


def cmd_config(args: argparse.Namespace) -> int:
    # The same checks the other commands make, for the default profile they use.
    path = config.config_path()
    print(f"config file: {path}")
    if not path.exists():
        print("not found: the built-in defaults are used")
    load_config(config.DEFAULT_PROFILE)
    print(f"profile {config.DEFAULT_PROFILE!r} (the one the commands use): loaded ok")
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
        # A failed dictation keeps its audio even with keep_audio off.
        keep = cfg.keep_audio or error is not None
        history.save(cfg.history_dir, text, wav if keep else None, args.profile, error=error)

    result = session.run_session(
        paths(),
        lambda: load_engine(cfg, args.profile),
        cfg.max_seconds,
        # A margin, so the session's own limit ends a recording first.
        recorder_factory=lambda wav: Recorder(wav, max_seconds=cfg.max_seconds + 5),
        save=save,
        postprocess=lambda text: apply_replacements(text, cfg.replacements),
        keep_audio=cfg.keep_audio,
    )
    print(result, flush=True)
    return 1 if result == "failed" else 0


SHORTLIST = list(config.DEFAULT_PROFILES)


def cmd_bench(args: argparse.Namespace) -> int:
    from dictate import bench

    if not find_spec("jiwer"):
        raise config.ConfigError("bench needs `uv sync --group bench`")
    profiles = [args.draft_refs] if args.draft_refs else args.profile or SHORTLIST
    cfg = load_config()
    for name in profiles:
        load_config(name)
    try:
        clips = bench.load_clips(args.folder)
    except ValueError as exc:
        print(f"dictate: {exc}", file=sys.stderr)
        return 1
    if not clips:
        print(f"dictate: no .wav files in {args.folder}", file=sys.stderr)
        return 1
    if args.draft_refs:
        return draft_refs(cfg, args.draft_refs, clips)

    out = args.folder / "bench-results.json"
    clips_id = bench.fingerprint(clips)
    try:
        previous = json.loads(out.read_text()) if out.exists() else None
    except ValueError:
        previous = {"unreadable": True}
    effective = {name: effective_options(cfg, name) for name in cfg.profiles}
    results, notes = bench.merge_saved(previous, clips_id, effective)
    for note in notes:
        print(note, file=sys.stderr)
    for module in {engines.ENGINE_MODULES[cfg.profiles[n]["engine"]] for n in profiles}:
        importlib.import_module(module)
    for name in profiles:
        print(f"running {name}…", file=sys.stderr, flush=True)
        result = bench.run(name, lambda name=name: load_engine(cfg, name), clips)
        results[name] = {**bench.summarize(result, clips), "config": effective[name]}
        # Saved per profile, so a crash or Ctrl+C keeps what already finished.
        data = {"version": bench.RESULTS_VERSION, "clips": clips_id, "profiles": results}
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, out)

    summaries = list(results.values())
    print(bench.table(summaries))
    for s in summaries:
        for clip, text in s["hallucinations"].items():
            print(f"hallucination: {s['profile']} on {clip}: {text!r}")
        for clip, error in s["failed_clips"].items():
            print(f"failed: {s['profile']} on {clip}: {error.splitlines()[-1]}")
    print(f"results, including earlier runs and per-clip text: {out}", file=sys.stderr)
    return 0


def draft_refs(cfg: config.Config, profile: str, clips: list) -> int:
    missing = [c for c in clips if c.reference is None]
    engine = load_engine(cfg, profile)
    try:
        for clip in missing:
            text = engine.transcribe(clip.wav)
            if not text:
                # An empty .txt means "no speech", so never write one on the model's word.
                print(f"EMPTY draft for {clip.wav.name}: if it has no speech, create an empty .txt")
                continue
            clip.wav.with_suffix(".txt").write_text(text + "\n")
            print(f"drafted {clip.wav.with_suffix('.txt').name}")
    finally:
        engines.close(engine)
    print(
        f"Drafts come from {profile}, which biases WER toward it until they're corrected. "
        "Fix every draft to match what was actually said (fillers like um/uh are ignored "
        "either way), then run bench without --draft-refs."
    )
    return 0


def non_negative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return number


def version() -> str:
    try:
        return importlib.metadata.version("dictate")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dictate")
    sub = parser.add_subparsers(
        dest="command",
        required=True,
        metavar="{toggle,cancel,status,history,transcribe,bench,config}",
    )

    def add(name: str, func, help: str | None = None, profile: bool = False):
        p = sub.add_parser(name, help=help) if help else sub.add_parser(name)
        if profile:
            p.add_argument("--profile", default=config.DEFAULT_PROFILE)
        p.set_defaults(func=func)
        return p

    p = add("transcribe", cmd_transcribe, "transcribe a WAV file and print the text", True)
    p.add_argument("file", type=Path)
    p.add_argument("--timing", action="store_true", help="report load and transcribe times")
    add("toggle", cmd_toggle, "start recording, or stop and copy the transcript", True)
    add("cancel", cmd_cancel, "discard the current recording")
    add("status", cmd_status, "show whether a recording is in progress")
    add("config", cmd_config, "show which config file is used and whether it loads")
    p = add("history", cmd_history, "print recent transcripts")
    p.add_argument("-n", "--count", type=non_negative, default=5)
    p = add("bench", cmd_bench, "compare profiles on a folder of WAV + TXT reference files")
    p.add_argument("folder", type=Path)
    p.add_argument("--profile", action="append", help=f"repeatable; default {SHORTLIST}")
    p.add_argument("--draft-refs", metavar="PROFILE", help="write missing .txt drafts and exit")
    add("_session", cmd_session, profile=True)
    parser.add_argument("--version", action="version", version=f"dictate {version()}")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except config.ConfigError as exc:
        if args.command in ("toggle", "_session"):
            notify("Dictation config error", str(exc), "critical")
        print(f"dictate: {exc}", file=sys.stderr)
        return 2
