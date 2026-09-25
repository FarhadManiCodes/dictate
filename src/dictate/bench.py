"""Compare engine profiles on a folder of recordings.

Each `name.wav` may have a `name.txt` reference. An empty reference marks a clip with no
speech, where any output counts as a hallucination.
"""

import re
import time
import traceback
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from dictate import engines
from dictate.engines import Engine

SAMPLE_FORMAT = (16000, 1, 2)
APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})
# Dropped from both sides: whether a transcript keeps fillers is style, not accuracy.
FILLERS = {"um", "umm", "uh", "uhh", "uhm", "erm", "hm", "hmm", "mm", "mhm"}
RESULTS_VERSION = 3
REQUIRED_KEYS = {
    "profile",
    "error",
    "wer",
    "inserted_words",
    "insertion_rate",
    "formatted_wer",
    "hallucinations",
    "silent_clips",
    "failed_clips",
    "load_s",
    "rtfx",
    "config",
}


@dataclass
class Clip:
    wav: Path
    reference: str | None
    seconds: float

    @property
    def silent(self) -> bool:
        return self.reference is not None and not normalize(self.reference)


@dataclass
class Result:
    profile: str
    load_seconds: float = 0.0
    error: str | None = None
    outputs: dict[str, str | None] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


def load_clips(folder: Path) -> list[Clip]:
    """Read every clip up front, so a bad file fails before any model loads."""
    clips, bad = [], []
    for path in sorted(folder.glob("*.wav")):
        try:
            with wave.open(str(path)) as w:
                fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth())
                seconds = w.getnframes() / w.getframerate()
        except (wave.Error, EOFError) as exc:
            bad.append(f"{path.name}: {exc}")
            continue
        if fmt != SAMPLE_FORMAT:
            bad.append(f"{path.name}: {fmt[0]} Hz, {fmt[1]} ch, {fmt[2] * 8}-bit")
            continue
        ref = path.with_suffix(".txt")
        text = ref.read_text(encoding="utf-8-sig") if ref.exists() else None
        clips.append(Clip(path, text, seconds))
    if bad:
        raise ValueError("need 16 kHz mono 16-bit WAVs:\n  " + "\n  ".join(bad))
    return clips


def run(profile: str, factory: Callable[[], Engine], clips: list[Clip]) -> Result:
    result = Result(profile)
    t0 = time.perf_counter()
    try:
        engine = factory()
    except Exception as exc:
        result.error = f"load: {exc}"
        return result
    result.load_seconds = time.perf_counter() - t0
    try:
        for clip in clips:
            t0 = time.perf_counter()
            try:
                result.outputs[clip.wav.name] = engine.transcribe(clip.wav)
            except Exception:
                result.outputs[clip.wav.name] = None
                result.errors[clip.wav.name] = traceback.format_exc(limit=1).strip()
            result.seconds[clip.wav.name] = time.perf_counter() - t0
    finally:
        engines.close(engine)
    return result


# Spelling style, not recognition: mapped the same way on both sides.
EQUIVALENTS = {
    "1st": "first",
    "2nd": "second",
    "3rd": "third",
    "4th": "fourth",
    "5th": "fifth",
    "let's": "let us",
    "i'm": "i am",
    "it's": "it is",
    "that's": "that is",
    "don't": "do not",
    "can't": "cannot",
    "we're": "we are",
    "you're": "you are",
    "there's": "there is",
    "what's": "what is",
    "isn't": "is not",
    "i've": "i have",
    "we'll": "we will",
    "i'll": "i will",
    "okay": "ok",
}


def normalize(text: str) -> str:
    text = text.translate(APOSTROPHES).lower()
    text = re.sub(r"[^\w']+|_", " ", text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
    words = (EQUIVALENTS.get(w, w) for w in text.split() if w not in FILLERS)
    return " ".join(words)


def fingerprint(clips: list[Clip]) -> str:
    """Identifies audio and references, so results from different sets aren't mixed."""
    import hashlib

    digest = hashlib.sha256()
    for c in clips:
        ref = "\0none" if c.reference is None else " ".join(c.reference.split())
        digest.update(f"{c.wav.name}\0{ref}\0".encode())
        digest.update(hashlib.sha256(c.wav.read_bytes()).digest())
    return digest.hexdigest()[:16]


def _measures(refs: list[str], hyps: list[str]) -> dict | None:
    import jiwer

    if not refs:
        return None
    out = jiwer.process_words(refs, hyps)
    ref_words = out.hits + out.substitutions + out.deletions
    return {
        "wer": out.wer,
        "insertions": out.insertions,
        "insertion_rate": out.insertions / ref_words if ref_words else 0.0,
    }


def summarize(result: Result, clips: list[Clip]) -> dict:
    done = [c for c in clips if result.outputs.get(c.wav.name) is not None]
    # Failed clips score as empty output, so crashing on hard clips can't flatter WER.
    scored = [c for c in clips if c.reference and normalize(c.reference)]
    refs = [c.reference for c in scored]
    hyps = [result.outputs.get(c.wav.name) or "" for c in scored]
    words = _measures([normalize(r) for r in refs], [normalize(h) for h in hyps])
    formatted = _measures([" ".join(r.split()) for r in refs], [" ".join(h.split()) for h in hyps])
    audio = sum(c.seconds for c in done)
    compute = sum(result.seconds[c.wav.name] for c in done)
    return {
        "profile": result.profile,
        "error": result.error,
        "wer": words and words["wer"],
        "inserted_words": words and words["insertions"],
        "insertion_rate": words and words["insertion_rate"],
        "formatted_wer": formatted and formatted["wer"],
        "hallucinations": {
            c.wav.name: result.outputs[c.wav.name]
            for c in done
            if c.silent and result.outputs[c.wav.name].strip()
        },
        "silent_clips": sum(c.silent for c in done),
        "failed_clips": result.errors,
        "load_s": result.load_seconds,
        "rtfx": audio / compute if compute else None,
        "per_clip": {
            c.wav.name: {"seconds": result.seconds[c.wav.name], "text": result.outputs[c.wav.name]}
            for c in clips
            if c.wav.name in result.seconds
        },
    }


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def table(summaries: list[dict]) -> str:
    lines = [
        "| Profile | WER | Inserted words | Hallucinated on no-speech | WER incl. case/punct "
        "| Load | Time per 60 s | Failed clips |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        if s["error"]:
            error = s["error"].splitlines()[0].replace("|", "/")
            lines.append(f"| {s['profile']} | {error} |||||||")
            continue
        per_minute = "–" if not s["rtfx"] else f"{60 / s['rtfx']:.1f}s"
        inserted = (
            "–"
            if s["inserted_words"] is None
            else f"{s['inserted_words']} ({_pct(s['insertion_rate'])})"
        )
        lines.append(
            f"| {s['profile']} | {_pct(s['wer'])} | {inserted} "
            f"| {len(s['hallucinations'])}/{s['silent_clips']} | {_pct(s['formatted_wer'])} "
            f"| {s['load_s']:.1f}s | {per_minute} | {len(s['failed_clips'])} |"
        )
    return "\n".join(lines)


def merge_saved(saved: object, clips_id: str, profiles: dict[str, dict]) -> tuple[dict, list[str]]:
    """Keep earlier results only if they used these clips and the same profile settings."""
    notes = []
    if not (isinstance(saved, dict) and saved.get("version") == RESULTS_VERSION):
        return {}, ["earlier results use an old format; starting fresh"] if saved else []
    if saved.get("clips") != clips_id:
        return {}, ["clips or references changed since the last run; starting fresh"]
    if not isinstance(saved.get("profiles"), dict):
        return {}, ["earlier results are unreadable; starting fresh"]
    kept = {}
    for name, summary in saved["profiles"].items():
        if not isinstance(summary, dict) or not summary.keys() >= REQUIRED_KEYS:
            notes.append(f"dropped {name}: unreadable entry")
            continue
        if profiles.get(name) != summary.get("config"):
            notes.append(f"dropped {name}: its profile settings changed")
            continue
        kept[name] = summary
    return kept, notes
