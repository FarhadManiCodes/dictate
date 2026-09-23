"""Compare engine profiles on a folder of recordings.

Each `name.wav` may have a `name.txt` reference. An empty reference marks a clip with no
speech, where any output counts as a hallucination.
"""

import re
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from dictate.engines import Engine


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
    load_seconds: float
    outputs: dict[str, str] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)


def load_clips(folder: Path) -> list[Clip]:
    clips = []
    for wav in sorted(folder.glob("*.wav")):
        ref = wav.with_suffix(".txt")
        with wave.open(str(wav)) as w:
            seconds = w.getnframes() / w.getframerate()
        clips.append(Clip(wav, ref.read_text() if ref.exists() else None, seconds))
    return clips


def run(profile: str, factory: Callable[[], Engine], clips: list[Clip]) -> Result:
    t0 = time.perf_counter()
    engine = factory()
    result = Result(profile, time.perf_counter() - t0)
    for clip in clips:
        t0 = time.perf_counter()
        result.outputs[clip.wav.name] = engine.transcribe(clip.wav)
        result.seconds[clip.wav.name] = time.perf_counter() - t0
    return result


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w']+", " ", text.lower()).split())


def wer(references: list[str], hypotheses: list[str]) -> float | None:
    import jiwer

    pairs = [(r, h) for r, h in zip(references, hypotheses, strict=True) if r.strip()]
    if not pairs:
        return None
    refs, hyps = zip(*pairs, strict=True)
    return jiwer.wer(list(refs), list(hyps))


def summarize(result: Result, clips: list[Clip]) -> dict:
    scored = [c for c in clips if c.reference and c.reference.strip()]
    refs = [c.reference for c in scored]
    hyps = [result.outputs[c.wav.name] for c in scored]
    words = wer([normalize(r) for r in refs], [normalize(h) for h in hyps])
    formatted = wer([" ".join(r.split()) for r in refs], [" ".join(h.split()) for h in hyps])
    audio = sum(c.seconds for c in clips)
    compute = sum(result.seconds.values())
    return {
        "profile": result.profile,
        "wer": words,
        "formatted_wer": formatted,
        "hallucinations": {
            c.wav.name: result.outputs[c.wav.name]
            for c in clips
            if c.silent and result.outputs[c.wav.name].strip()
        },
        "silent_clips": sum(c.silent for c in clips),
        "load_s": result.load_seconds,
        "rtfx": audio / compute if compute else None,
        "slowest_s": max(result.seconds.values(), default=0.0),
    }


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def table(summaries: list[dict]) -> str:
    lines = [
        "| Profile | WER | WER incl. case/punct | Hallucinated | Load | RTFx | Slowest clip |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        rtfx = "–" if s["rtfx"] is None else f"{s['rtfx']:.1f}×"
        lines.append(
            f"| {s['profile']} | {_pct(s['wer'])} | {_pct(s['formatted_wer'])} "
            f"| {len(s['hallucinations'])}/{s['silent_clips']} | {s['load_s']:.1f}s "
            f"| {rtfx} | {s['slowest_s']:.1f}s |"
        )
    return "\n".join(lines)
