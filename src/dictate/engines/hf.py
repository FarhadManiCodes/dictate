"""Hugging Face transformers backends, used for model comparison (`uv sync --group bench`)."""

import wave
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCTC, AutoModelForMultimodalLM, AutoProcessor

SAMPLE_RATE = 16000


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path}: expected 16 kHz mono 16-bit WAV")
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768


class CtcEngine:
    def __init__(self, model: str):
        self._processor = AutoProcessor.from_pretrained(model)
        self._model = AutoModelForCTC.from_pretrained(model).eval()

    @torch.inference_mode()
    def transcribe(self, wav_path: Path) -> str:
        audio = read_wav(wav_path)
        if audio.size == 0:
            return ""
        inputs = self._processor([audio], sampling_rate=SAMPLE_RATE)
        outputs = self._model.generate(**inputs)
        return self._processor.batch_decode(outputs, skip_special_tokens=True)[0].strip()


class Qwen3AsrEngine:
    def __init__(self, model: str, language: str = "English"):
        self._processor = AutoProcessor.from_pretrained(model)
        self._model = AutoModelForMultimodalLM.from_pretrained(model).eval()
        self._language = language

    @torch.inference_mode()
    def transcribe(self, wav_path: Path) -> str:
        audio = read_wav(wav_path)
        if audio.size == 0:
            return ""
        inputs = self._processor.apply_transcription_request(
            audio=audio, language=self._language
        ).to(self._model.device, self._model.dtype)
        # Roughly 4 tokens per second of speech, with headroom.
        max_tokens = 64 + int(audio.size / SAMPLE_RATE * 8)
        output = self._model.generate(**inputs, max_new_tokens=max_tokens)
        generated = output[:, inputs["input_ids"].shape[1] :]
        return self._processor.decode(generated, return_format="transcription_only")[0].strip()
