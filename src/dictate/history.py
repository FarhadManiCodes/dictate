import json
import shutil
from datetime import datetime
from pathlib import Path


def save(
    history_dir: Path, text: str, wav: Path | None, profile: str, when: datetime | None = None
) -> dict:
    """Append a transcript to history, moving the recording alongside it when given."""
    when = when or datetime.now().astimezone()
    day = history_dir / when.strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    entry = {"time": when.isoformat(timespec="seconds"), "profile": profile, "text": text}
    if wav is not None:
        audio = day / f"{when.strftime('%H%M%S')}-{wav.stem}.wav"
        shutil.move(wav, audio)
        entry["audio"] = audio.name
    with open(day / "history.jsonl", "a") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def recent(history_dir: Path, count: int) -> list[dict]:
    entries: list[dict] = []
    for log in sorted(history_dir.glob("*/history.jsonl"), reverse=True):
        lines = log.read_text().splitlines()
        entries[:0] = [json.loads(line) for line in lines if line.strip()]
        if len(entries) >= count:
            break
    return entries[-count:] if count else []
