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

from dictate.engines import Engine

SAMPLE_FORMAT = (16000, 1, 2)
APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})


@dataclass
class Clip:
    wav: Path
    reference: str | None
    seconds: float

    @property
    def silent(self) -> bool:
        return self.reference is not None and not self.reference.strip()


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
    for clip in clips:
        t0 = time.perf_counter()
        try:
            result.outputs[clip.wav.name] = engine.transcribe(clip.wav)
        except Exception:
            result.outputs[clip.wav.name] = None
            result.errors[clip.wav.name] = traceback.format_exc(limit=1).strip()
        result.seconds[clip.wav.name] = time.perf_counter() - t0
    return result


def normalize(text: str) -> str:
    text = text.translate(APOSTROPHES).lower()
    text = re.sub(r"[^\w']+|_", " ", text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
    return " ".join(text.split())


def _measures(refs: list[str], hyps: list[str]) -> dict | None:
    import jiwer

    if not refs:
        return None
    out = jiwer.process_words(refs, hyps)
    return {"wer": out.wer, "insertions": out.insertions}


def summarize(result: Result, clips: list[Clip]) -> dict:
    done = [c for c in clips if result.outputs.get(c.wav.name) is not None]
    scored = [c for c in done if c.reference and normalize(c.reference)]
    refs = [c.reference for c in scored]
    hyps = [result.outputs[c.wav.name] for c in scored]
    words = _measures([normalize(r) for r in refs], [normalize(h) for h in hyps])
    formatted = _measures([" ".join(r.split()) for r in refs], [" ".join(h.split()) for h in hyps])
    audio = sum(c.seconds for c in done)
    compute = sum(result.seconds[c.wav.name] for c in done)
    return {
        "profile": result.profile,
        "error": result.error,
        "wer": words and words["wer"],
        "inserted_words": words and words["insertions"],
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
            lines.append(f"| {s['profile']} | {s['error']} |||||||")
            continue
        per_minute = "–" if not s["rtfx"] else f"{60 / s['rtfx']:.1f}s"
        inserted = "–" if s["inserted_words"] is None else str(s["inserted_words"])
        lines.append(
            f"| {s['profile']} | {_pct(s['wer'])} | {inserted} "
            f"| {len(s['hallucinations'])}/{s['silent_clips']} | {_pct(s['formatted_wer'])} "
            f"| {s['load_s']:.1f}s | {per_minute} | {len(s['failed_clips'])} |"
        )
    return "\n".join(lines)
