import wave
from pathlib import Path

import pytest

from dictate import bench

pytest.importorskip("jiwer")


def write_wav(path: Path, seconds: float) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * int(16000 * seconds))


class ScriptedEngine:
    def __init__(self, outputs: dict[str, str]):
        self.outputs = outputs

    def transcribe(self, wav_path: Path) -> str:
        return self.outputs[wav_path.name]


@pytest.fixture
def clips(tmp_path) -> list[bench.Clip]:
    write_wav(tmp_path / "a.wav", 2)
    (tmp_path / "a.txt").write_text("Hello, world. How are you?\n")
    write_wav(tmp_path / "quiet.wav", 1)
    (tmp_path / "quiet.txt").write_text("")
    write_wav(tmp_path / "unlabelled.wav", 1)
    return bench.load_clips(tmp_path)


def test_load_clips(clips):
    assert [c.wav.name for c in clips] == ["a.wav", "quiet.wav", "unlabelled.wav"]
    assert [c.silent for c in clips] == [False, True, False]
    assert clips[0].seconds == 2
    assert clips[2].reference is None


def test_normalize_ignores_case_and_punctuation():
    assert bench.normalize("Hello, World! It's  fine.") == "hello world it's fine"


def test_summary_scores_words_formatting_and_hallucinations(clips):
    engine = ScriptedEngine(
        {"a.wav": "hello world how are you", "quiet.wav": "Thank you.", "unlabelled.wav": "x"}
    )
    summary = bench.summarize(bench.run("fake", lambda: engine, clips), clips)
    assert summary["wer"] == 0
    assert summary["formatted_wer"] > 0
    assert summary["hallucinations"] == {"quiet.wav": "Thank you."}
    assert summary["silent_clips"] == 1
    assert "| fake | 0.0% |" in bench.table([summary])


def test_summary_without_references(tmp_path):
    write_wav(tmp_path / "x.wav", 1)
    clips = bench.load_clips(tmp_path)
    summary = bench.summarize(
        bench.run("fake", lambda: ScriptedEngine({"x.wav": ""}), clips), clips
    )
    assert summary["wer"] is None
    assert "| – |" in bench.table([summary])
