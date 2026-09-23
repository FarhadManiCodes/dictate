import wave
from pathlib import Path

import onnx_asr

# Each VAD segment is transcribed separately and gets its own casing and final period, so
# only split at long pauses. Segments are capped so memory stays bounded for long rambles.
VAD_OPTIONS = {"max_speech_duration_s": 60, "min_silence_duration_ms": 1500}


class OnnxAsrEngine:
    def __init__(self, model: str = "nemo-parakeet-tdt-0.6b-v2", quantization: str | None = "int8"):
        if quantization in ("", "none"):
            quantization = None
        asr = onnx_asr.load_model(model, quantization=quantization)
        self._model = asr.with_vad(onnx_asr.load_vad("silero"), **VAD_OPTIONS)

    def transcribe(self, wav_path: Path) -> str:
        with wave.open(str(wav_path)) as wav:
            if wav.getnframes() == 0:
                return ""
        segments = self._model.recognize(str(wav_path), channel="mean")
        return " ".join(filter(None, (seg.text.strip() for seg in segments)))
