"""Silero VAD on onnxruntime: splits audio into speech segments and drops silence.

The encoding, thresholds and merging are ported from onnx-asr 0.12.0 (MIT,
github.com/istupakov/onnx-asr: models/silero.py and vad.py), so segments are identical.
"""

from collections.abc import Iterator

import numpy as np
import onnxruntime as ort

from dictate.engines import hub

MODEL = ("istupakov/silero-vad-onnx", "silero_vad.onnx")
REVISION = "b3e3ee3cce4c11ceb63b1a0b229d916069c1ddf6"
MODEL_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"

# Each segment is transcribed separately and gets its own casing and final period, so
# only split at long pauses. Segments are capped so memory stays bounded for long rambles.
VAD_OPTIONS = {"max_speech_duration_s": 60, "min_silence_duration_ms": 1500}
TAIL_SECONDS = 0.5

HOP, CONTEXT = 512, 64  # at 16 kHz
# 0.35 as float32, as onnx-asr compared it, so the boundary behaves identically.
THRESHOLD, NEG_THRESHOLD = 0.5, float(np.float32(0.35))
MIN_SPEECH_MS, SPEECH_PAD_MS = 250, 30


class SpeechSegmenter:
    """Silero VAD, for engines without built-in VAD."""

    def __init__(self):
        path = hub.fetch(*MODEL, revision=REVISION, sha256=MODEL_SHA256)
        # One thread, as upstream Silero does: a little slower, far less CPU.
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self._model = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])

    def segments(self, audio: np.ndarray, sample_rate: int) -> Iterator[np.ndarray]:
        if sample_rate != 16000:
            raise ValueError(f"VAD needs 16 kHz audio, not {sample_rate}")
        spans = _merge(_find(self._probabilities(audio)), audio.size, sample_rate)
        # Silero cuts right at the last word; some decoders (Nemotron) drop a word that ends
        # the input with no trailing silence, so each segment gets a little.
        tail = np.zeros(int(TAIL_SECONDS * sample_rate), dtype=audio.dtype)
        for start, end in spans:
            yield np.concatenate([audio[start:end], tail])

    def _probabilities(self, audio: np.ndarray) -> Iterator[float]:
        """Speech probability per 512-sample hop; each frame sees 64 samples of context."""
        audio = audio.astype(np.float32, copy=False)[None, :]
        state = np.zeros((2, 1, 128), dtype=np.float32)
        sr = np.array([16000], dtype=np.int64)

        def run(frame: np.ndarray) -> float:
            nonlocal state
            out, state = self._model.run(
                ["output", "stateN"], {"input": frame, "state": state, "sr": sr}
            )
            return float(out[0, 0])

        n = audio.shape[1]
        yield run(np.pad(audio[:, :HOP], ((0, 0), (CONTEXT, max(HOP - n, 0)))))
        if n <= HOP:  # shorter than one hop: the first frame covered it all
            return
        if n >= CONTEXT + HOP:
            frames = np.lib.stride_tricks.sliding_window_view(audio, CONTEXT + HOP, axis=-1)
            for frame in frames[0, HOP - CONTEXT :: HOP]:
                yield run(frame[None, :])
        if last := n % HOP:
            yield run(np.pad(audio[:, -last - CONTEXT :], ((0, 0), (0, HOP - last))))


def _find(probabilities) -> Iterator[tuple[int, int]]:
    """Raw speech spans, with hysteresis: start at >= 0.5, end below 0.35."""
    speaking, start = False, 0
    for i, p in enumerate([*probabilities, 0.0]):
        if not speaking and p >= THRESHOLD:
            speaking, start = True, i * HOP
        elif speaking and p < NEG_THRESHOLD:
            speaking = False
            yield start, i * HOP


def _merge(spans, length: int, sample_rate: int) -> Iterator[tuple[int, int]]:
    """Join spans across short pauses, drop blips, pad, and split what's too long."""
    pad = SPEECH_PAD_MS * sample_rate // 1000
    min_speech = MIN_SPEECH_MS * sample_rate // 1000 - 2 * pad
    max_speech = int(VAD_OPTIONS["max_speech_duration_s"] * sample_rate) - 2 * pad
    min_silence = VAD_OPTIONS["min_silence_duration_ms"] * sample_rate // 1000 + 2 * pad
    never = 10**15
    cur_start, cur_end = -never, -never
    for start, end in [*spans, (length, length), (never, never)]:
        if start - cur_end < min_silence and end - cur_start < max_speech:
            cur_end = end
            continue
        if cur_start < length and cur_end > cur_start and cur_end - cur_start > min_speech:
            yield max(cur_start - pad, 0), min(cur_end + pad, length)
        while end - start > max_speech:
            yield max(start - pad, 0), start + max_speech + pad
            start += max_speech
        cur_start, cur_end = start, end
