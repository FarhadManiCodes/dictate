"""Hugging Face transformers backends, used for model comparison (`uv sync --group bench-hf`).

Like the onnx-asr engine, they transcribe Silero VAD segments rather than raw audio, so a
comparison measures the models rather than the presence of a silence filter. `vad = "off"`
feeds the whole clip instead.
"""

from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCTC, AutoModelForMultimodalLM, AutoProcessor

from dictate.engines.audio import SAMPLE_RATE, read_wav
from dictate.engines.vad import SpeechSegmenter


class _HfEngine:
    def __init__(self, vad: str):
        if vad not in ("on", "off"):
            raise ValueError(f"vad must be 'on' or 'off', not {vad!r}")
        self._segmenter = SpeechSegmenter() if vad == "on" else None

    def transcribe(self, wav_path: Path) -> str:
        audio = read_wav(wav_path)
        if audio.size == 0:
            return ""
        if self._segmenter is None:
            return self._transcribe(audio)
        texts = (self._transcribe(seg) for seg in self._segmenter.segments(audio, SAMPLE_RATE))
        return " ".join(filter(None, texts))

    def _transcribe(self, audio: np.ndarray) -> str:
        raise NotImplementedError


class CtcEngine(_HfEngine):
    def __init__(self, model: str, vad: str = "on"):
        super().__init__(vad)
        self._processor = AutoProcessor.from_pretrained(model)
        self._model = AutoModelForCTC.from_pretrained(model).eval()

    @torch.inference_mode()
    def _transcribe(self, audio: np.ndarray) -> str:
        inputs = self._processor([audio], sampling_rate=SAMPLE_RATE)
        outputs = self._model.generate(**inputs)
        return self._processor.batch_decode(outputs, skip_special_tokens=True)[0].strip()


class Qwen3AsrEngine(_HfEngine):
    def __init__(self, model: str, language: str = "English", vad: str = "on"):
        super().__init__(vad)
        self._processor = AutoProcessor.from_pretrained(model)
        self._model = AutoModelForMultimodalLM.from_pretrained(model).eval()
        self._language = language

    @torch.inference_mode()
    def _transcribe(self, audio: np.ndarray) -> str:
        inputs = self._processor.apply_transcription_request(
            audio=audio, language=self._language
        ).to(self._model.device, self._model.dtype)
        # Roughly 4 tokens per second of speech, with headroom.
        max_tokens = 64 + int(audio.size / SAMPLE_RATE * 8)
        output = self._model.generate(**inputs, max_new_tokens=max_tokens)
        generated = output[:, inputs["input_ids"].shape[1] :]
        return self._processor.decode(generated, return_format="transcription_only")[0].strip()
