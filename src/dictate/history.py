import itertools
import json
import os
import shutil
from datetime import datetime
from pathlib import Path


def save(
    history_dir: Path,
    text: str,
    wav: Path | None,
    profile: str,
    when: datetime | None = None,
    error: str | None = None,
) -> dict:
    """Append a transcript to history, moving the recording alongside it when given.

    Each dictation is a pair named by its time, "2026-09-27 12.04.wav" and ".txt"
    (dots: macOS forbids colons; the .txt says why if it failed), next to history.jsonl,
    which `dictate history` reads.
    Everything is private to the user: these are voice recordings.
    """
    when = when or datetime.now().astimezone()
    if not history_dir.exists():
        history_dir.mkdir(mode=0o700, parents=True)
        history_dir.chmod(0o700)
    day = history_dir / when.strftime("%Y-%m-%d")
    day.mkdir(mode=0o700, exist_ok=True)
    # Tightens day dirs created before permissions were enforced; history_dir itself may
    # be a user-chosen existing directory, so only one we created is changed.
    day.chmod(0o700)
    entry = {"time": when.isoformat(timespec="seconds"), "profile": profile, "text": text}
    if error is not None:
        entry["error"] = error
    # Creating the .txt claims the name, so two saves in one minute can't collide.
    stem = base = when.strftime("%Y-%m-%d %H.%M")
    for n in itertools.count(2):
        if not (day / f"{stem}.wav").exists():  # a .txt deleted by hand leaves its .wav
            try:
                fd = os.open(day / f"{stem}.txt", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                break
            except FileExistsError:
                pass
        stem = f"{base} ({n})"
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write((text or f"(failed: {error or 'no text'})") + "\n")
    if wav is not None:
        audio = day / f"{stem}.wav"
        shutil.move(wav, audio)
        audio.chmod(0o600)
        entry["audio"] = audio.name
    try:
        _append_line(day / "history.jsonl", json.dumps(entry, ensure_ascii=False))
    except OSError as exc:  # the audio is already in history: say where
        raise OSError(f"{exc}; its audio is {audio}" if wav is not None else str(exc)) from exc
    return entry


def _append_line(path: Path, line: str) -> None:
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.fchmod(fd, 0o600)
        # Start on a fresh line if a previous write was torn.
        size = os.fstat(fd).st_size
        if size and os.pread(fd, 1, size - 1) != b"\n":
            line = "\n" + line
        os.write(fd, (line + "\n").encode())
    finally:
        os.close(fd)


def _parse(line: str) -> dict | None:
    try:
        entry = json.loads(line)
    except json.JSONDecodeError:
        return None
    if isinstance(entry, dict) and isinstance(entry.get("time"), str) and "text" in entry:
        return entry
    return None


def recent(history_dir: Path, count: int) -> list[dict]:
    if count <= 0:
        return []
    entries: list[dict] = []
    for log in sorted(history_dir.glob("*/history.jsonl"), reverse=True):
        # A write torn mid-character must not make the whole log unreadable.
        parsed = (_parse(line) for line in log.read_text(errors="replace").splitlines())
        entries[:0] = [entry for entry in parsed if entry]
        if len(entries) >= count:
            break
    return entries[-count:]
