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
    assert bench.normalize("Hello, World! It's  fine.") == "hello world it is fine"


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


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Don’t stop", "do not stop"),
        ("She said 'hello'.", "she said hello"),
        ("snake_case e-mail", "snake case e mail"),
    ],
)
def test_normalize_edge_cases(text, expected):
    assert bench.normalize(text) == expected


def test_bad_wavs_fail_before_any_model_runs(tmp_path):
    write_wav(tmp_path / "ok.wav", 1)
    with wave.open(str(tmp_path / "stereo.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(b"\0" * 400)
    (tmp_path / "junk.wav").write_bytes(b"not a wav")
    with pytest.raises(ValueError, match="junk.wav.*\n.*stereo.wav"):
        bench.load_clips(tmp_path)


def test_bom_only_reference_is_silent(tmp_path):
    write_wav(tmp_path / "q.wav", 1)
    (tmp_path / "q.txt").write_bytes("﻿\n".encode())
    assert bench.load_clips(tmp_path)[0].silent


def test_failing_clip_does_not_lose_the_run(clips):
    class Flaky(ScriptedEngine):
        def transcribe(self, wav_path: Path) -> str:
            if wav_path.name == "quiet.wav":
                raise ValueError("boom")
            return super().transcribe(wav_path)

    engine = Flaky({"a.wav": "hello world how are you", "unlabelled.wav": ""})
    summary = bench.summarize(bench.run("flaky", lambda: engine, clips), clips)
    assert summary["wer"] == 0
    assert list(summary["failed_clips"]) == ["quiet.wav"]
    assert summary["silent_clips"] == 0


def test_load_failure_is_reported(clips):
    def broken():
        raise RuntimeError("no torch")

    summary = bench.summarize(bench.run("broken", broken, clips), clips)
    assert summary["error"] == "load: no torch"
    assert "load: no torch" in bench.table([summary])


def test_insertions_count_invented_words(clips):
    engine = ScriptedEngine(
        {"a.wav": "hello world um so how are you", "quiet.wav": "", "unlabelled.wav": ""}
    )
    summary = bench.summarize(bench.run("fake", lambda: engine, clips), clips)
    assert summary["inserted_words"] == 1, "'um' is a filler; only 'so' is invented"
    assert summary["insertion_rate"] == 0.2


def test_failed_clip_counts_as_empty_output(clips):
    class Crashy(ScriptedEngine):
        def transcribe(self, wav_path: Path) -> str:
            raise RuntimeError("oom")

    summary = bench.summarize(bench.run("crashy", lambda: Crashy({}), clips), clips)
    assert summary["wer"] == 1.0


def test_merge_keeps_only_matching_results(clips):
    clips_id = bench.fingerprint(clips)
    cfg = {"a": {"engine": "x"}, "b": {"engine": "y"}}
    saved = {
        "version": bench.RESULTS_VERSION,
        "clips": clips_id,
        "profiles": {
            "a": dict.fromkeys(bench.REQUIRED_KEYS) | {"config": {"engine": "x"}},
            "b": dict.fromkeys(bench.REQUIRED_KEYS) | {"config": {"engine": "old"}},
        },
    }
    kept, notes = bench.merge_saved(saved, clips_id, cfg)
    assert list(kept) == ["a"]
    assert notes == ["dropped b: its profile settings changed"]
    assert bench.merge_saved(saved, "other", cfg)[0] == {}
    assert bench.merge_saved({"summary": [], "outputs": {}}, clips_id, cfg)[0] == {}
    assert bench.merge_saved(None, clips_id, cfg) == ({}, [])


def test_fingerprint_changes_with_references(clips):
    before = bench.fingerprint(clips)
    clips[0].reference = "something else"
    assert bench.fingerprint(clips) != before


def test_filler_only_reference_counts_as_silent(tmp_path):
    write_wav(tmp_path / "n.wav", 1)
    (tmp_path / "n.txt").write_text("Mm.\n")
    clips = bench.load_clips(tmp_path)
    assert clips[0].silent
    summary = bench.summarize(
        bench.run("x", lambda: ScriptedEngine({"n.wav": "Thanks for watching."}), clips), clips
    )
    assert summary["hallucinations"] == {"n.wav": "Thanks for watching."}


def test_fingerprint_changes_with_audio_and_formatting(tmp_path):
    write_wav(tmp_path / "a.wav", 1)
    (tmp_path / "a.txt").write_text("hello world")
    before = bench.fingerprint(bench.load_clips(tmp_path))
    (tmp_path / "a.txt").write_text("Hello, world.")
    after_punct = bench.fingerprint(bench.load_clips(tmp_path))
    write_wav(tmp_path / "a.wav", 2)
    after_audio = bench.fingerprint(bench.load_clips(tmp_path))
    assert len({before, after_punct, after_audio}) == 3


@pytest.mark.parametrize(
    "saved",
    [
        {"version": bench.RESULTS_VERSION, "clips": "c", "profiles": []},
        {"version": bench.RESULTS_VERSION, "clips": "c", "profiles": {"a": "x"}},
        {"version": bench.RESULTS_VERSION, "clips": "c", "profiles": {"a": {"config": {}}}},
    ],
)
def test_merge_survives_hand_edited_results(saved):
    assert bench.merge_saved(saved, "c", {"a": {}})[0] == {}


def test_normalize_maps_spelling_style():
    assert bench.normalize("The 3rd idea, let's say I'm okay") == bench.normalize(
        "the third idea let us say i am ok"
    )


def test_run_closes_engine_even_when_clips_fail(clips):
    class Closing(ScriptedEngine):
        closed = False

        def transcribe(self, wav_path: Path) -> str:
            raise RuntimeError("boom")

        def close(self) -> None:
            Closing.closed = True

    bench.run("x", lambda: Closing({}), clips)
    assert Closing.closed
