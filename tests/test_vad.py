import numpy as np
import pytest

from dictate.engines import vad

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
    assert len(result) == 2  # the 1 s pause joins, the 2 s pause splits (limit 1.5 s)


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
    """Scripted probabilities; records each frame's length."""

    def __init__(self, probabilities):
        self.probabilities = iter(probabilities)
        self.frames = []

    def run(self, outputs, inputs):
        self.frames.append(inputs["input"].shape)
        return np.array([[next(self.probabilities)]], np.float32), inputs["state"]


@pytest.mark.parametrize("samples", [100, HOP, HOP + 10, 10 * HOP, 10 * HOP + 7])
def test_every_frame_has_context_and_every_sample_is_covered(samples):
    segmenter = vad.SpeechSegmenter.__new__(vad.SpeechSegmenter)
    segmenter._model = FakeModel([0.0] * 100)
    probs = list(segmenter._probabilities(np.zeros(samples, np.float32)))
    assert set(segmenter._model.frames) == {(1, vad.CONTEXT + HOP)}
    assert len(probs) == max(1, -(-samples // HOP))  # one per hop, rounding up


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
