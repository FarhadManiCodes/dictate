from collections.abc import Iterator

import numpy as np
import onnx_asr

# Each segment is transcribed separately and gets its own casing and final period, so
# only split at long pauses. Segments are capped so memory stays bounded for long rambles.
VAD_OPTIONS = {"max_speech_duration_s": 60, "min_silence_duration_ms": 1500}


class SpeechSegmenter:
    """The same Silero VAD the onnx-asr engine uses, for engines without built-in VAD."""

    def __init__(self):
        self._vad = onnx_asr.load_vad("silero")

    def segments(self, audio: np.ndarray, sample_rate: int) -> Iterator[np.ndarray]:
        spans = self._vad.segment_batch(
            audio[None, :], np.array([audio.size]), sample_rate, **VAD_OPTIONS
        )
        for start, end in next(iter(spans)):
            yield audio[start:end]
