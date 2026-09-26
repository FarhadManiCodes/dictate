from pathlib import Path

import numpy as np
import pytest

from dictate.engines import vad
from dictate.engines.audio import read_wav

HOP = vad.HOP
SR = 16000


def spans(probabilities, seconds):
    return list(vad._merge(vad._find(probabilities), int(seconds * SR), SR))


def hops(seconds):
    return int(seconds * SR / HOP)


def test_hysteresis_keeps_speech_between_the_two_thresholds():
    # Starts at >= 0.5, stays on while >= 0.35, ends below it.
    probs = [0.0] * 10 + [0.6] + [0.4] * 30 + [0.2] * 10
    assert list(vad._find(probs)) == [(10 * HOP, 41 * HOP)]


def test_speech_running_to_the_end_is_closed():
    assert list(vad._find([0.0, 0.9, 0.9])) == [(HOP, 3 * HOP)]


def test_short_pauses_merge_and_long_ones_split():
    speech, short, long_ = [0.9] * hops(2), [0.0] * hops(1), [0.0] * hops(2)
    probs = speech + short + speech + long_ + speech
    result = spans(probs, len(probs) * HOP / SR)
    pad = vad.SPEECH_PAD_MS * SR // 1000
    second_start = (3 * hops(2) + hops(1)) * HOP  # after speech, 1 s, speech, 2 s pause
    # The 1 s pause joins, the 2 s pause splits (the limit is 1.5 s).
    assert result == [
        (0, 2 * hops(2) * HOP + hops(1) * HOP + pad),
        (second_start - pad, len(probs) * HOP),
    ]


def test_blips_are_dropped_and_padding_stays_inside_the_audio():
    probs = [0.9] * 3 + [0.0] * hops(3) + [0.9] * hops(1)
    length = len(probs) * HOP / SR
    result = spans(probs, length)
    assert len(result) == 1  # the 3-hop (0.1 s) blip is below 250 ms
    start, end = result[0]
    assert end == int(length * SR)  # padded, but clamped to the audio's end
    assert start == (3 + hops(3)) * HOP - vad.SPEECH_PAD_MS * SR // 1000


def test_long_speech_is_capped_at_60_seconds():
    probs = [0.9] * hops(150)
    result = spans(probs, 150)
    assert len(result) == 3
    assert all(end - start <= 60 * SR for start, end in result)


def test_silence_gives_nothing():
    assert spans([0.0] * 100, 100 * HOP / SR) == []


class FakeModel:
    """Scripted probabilities; records each frame and passes on a counting state."""

    def __init__(self, probabilities):
        self.probabilities = iter(probabilities)
        self.frames = []
        self.states = []

    def run(self, outputs, inputs):
        self.frames.append(inputs["input"].copy())
        self.states.append(float(inputs["state"][0, 0, 0]))
        return np.array([[next(self.probabilities)]], np.float32), inputs["state"] + 1


@pytest.mark.parametrize("samples", [100, HOP, HOP + 10, 600, 2 * HOP, 10 * HOP, 10 * HOP + 7])
def test_frames_are_aligned_with_context_and_cover_every_sample(samples):
    segmenter = vad.SpeechSegmenter.__new__(vad.SpeechSegmenter)
    segmenter._model = FakeModel([0.0] * 100)
    audio = np.arange(1, samples + 1, dtype=np.float32)  # distinct, non-zero values
    probs = list(segmenter._probabilities(audio))
    count = max(1, -(-samples // HOP))  # one per hop, rounding up
    assert len(probs) == count
    padded = np.concatenate([np.zeros(vad.CONTEXT), audio, np.zeros(HOP + vad.CONTEXT)])
    for k, frame in enumerate(segmenter._model.frames):
        # Frame k is hop k plus the 64 samples before it, zero-padded at the edges.
        assert frame.shape == (1, vad.CONTEXT + HOP)
        assert np.array_equal(frame[0], padded[k * HOP : k * HOP + vad.CONTEXT + HOP])
    assert segmenter._model.states == list(range(count))  # state carried frame to frame


def test_segments_get_a_silent_tail():
    segmenter = vad.SpeechSegmenter.__new__(vad.SpeechSegmenter)
    segmenter._model = FakeModel([0.9] * hops(1) + [0.0] * (hops(3) + 5))
    audio = np.ones(hops(4) * HOP, np.float32)
    (segment,) = segmenter.segments(audio, SR)
    tail = int(vad.TAIL_SECONDS * SR)
    assert not segment[-tail:].any()
    assert segment[:-tail].all()


def test_other_sample_rates_are_refused():
    segmenter = vad.SpeechSegmenter.__new__(vad.SpeechSegmenter)
    with pytest.raises(ValueError, match="16 kHz"):
        list(segmenter.segments(np.zeros(100, np.float32), 8000))


SAMPLES = Path(__file__).parent.parent / "samples"


@pytest.fixture
def real_segmenter(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    try:
        return vad.SpeechSegmenter()
    except Exception:
        pytest.skip("Silero model not downloaded")


@pytest.mark.parametrize("clip", ["background.wav", "silence.wav", "typing.wav"])
def test_the_real_model_finds_no_speech_in_noise(real_segmenter, clip):
    if not (SAMPLES / clip).exists():
        pytest.skip("private samples not present")
    assert list(real_segmenter.segments(read_wav(SAMPLES / clip), SR)) == []
