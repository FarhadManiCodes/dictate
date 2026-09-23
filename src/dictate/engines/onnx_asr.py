from pathlib import Path

import onnx_asr


class OnnxAsrEngine:
    def __init__(
        self,
        model: str = "nemo-parakeet-tdt-0.6b-v2",
        quantization: str | None = "int8",
        vad: bool = True,
    ):
        asr = onnx_asr.load_model(model, quantization=quantization)
        # Most models accept only ~20-30 s per call; VAD splits longer audio into segments.
        self._model = asr.with_vad(onnx_asr.load_vad("silero")) if vad else asr
        self._vad = vad

    def transcribe(self, wav_path: Path) -> str:
        result = self._model.recognize(str(wav_path))
        if self._vad:
            return " ".join(seg.text.strip() for seg in result if seg.text.strip())
        return result.strip()
