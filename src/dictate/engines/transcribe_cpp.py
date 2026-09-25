"""transcribe.cpp backend: GGUF models on ggml, including the Vulkan GPU backend.

Like the other engines, it transcribes Silero VAD segments; `vad = "off"` feeds whole clips.
"""

from pathlib import Path

import transcribe_cpp
from huggingface_hub import hf_hub_download

from dictate.engines.hf import SAMPLE_RATE, read_wav
from dictate.engines.vad import SpeechSegmenter


class TranscribeCppEngine:
    def __init__(self, model: str, file: str, backend: str = "vulkan", vad: str = "on"):
        if vad not in ("on", "off"):
            raise ValueError(f"vad must be 'on' or 'off', not {vad!r}")
        path = hf_hub_download(model, file)
        self._model = transcribe_cpp.Model(path, backend=backend)
        self._session = self._model.session()
        self._segmenter = SpeechSegmenter() if vad == "on" else None

    def transcribe(self, wav_path: Path) -> str:
        audio = read_wav(wav_path)
        if audio.size == 0:
            return ""
        chunks = (
            [audio] if self._segmenter is None else self._segmenter.segments(audio, SAMPLE_RATE)
        )
        texts = (self._session.run(chunk).text.strip() for chunk in chunks)
        return " ".join(filter(None, texts))
