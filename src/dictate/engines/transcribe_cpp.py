"""transcribe.cpp backend: GGUF models on ggml, including the Vulkan GPU backend.

Like the other engines, it transcribes Silero VAD segments; `vad = "off"` feeds whole clips.
"""

import sys
from pathlib import Path

import transcribe_cpp
from huggingface_hub import hf_hub_download, try_to_load_from_cache

from dictate.engines.audio import SAMPLE_RATE, read_wav
from dictate.engines.vad import SpeechSegmenter

_last_error: list[str] = []


def _log(level: int, message: str) -> None:
    # Keep warnings and errors (2, 3); per-run decoder stats are info-level noise.
    if level in (2, 3):
        print(message.rstrip(), file=sys.stderr)
        if not _last_error:  # the first error names the cause; later ones are fallout
            _last_error.append(message.strip())


transcribe_cpp.set_log_callback(_log)


class TranscribeCppEngine:
    def __init__(self, model: str, file: str, backend: str = "vulkan", vad: str = "on"):
        if vad not in ("on", "off"):
            raise ValueError(f"vad must be 'on' or 'off', not {vad!r}")
        # Checked before downloading, so a bad backend doesn't cost a multi-GB download.
        if not transcribe_cpp.backend_available(backend):
            devices = ", ".join(d.kind for d in transcribe_cpp.backends())
            raise ValueError(f"backend {backend!r} is not available here (found: {devices})")
        # A cached file needs no network round trip (and works offline).
        path = try_to_load_from_cache(model, file)
        if not isinstance(path, str):
            path = hf_hub_download(model, file)
        _last_error.clear()
        try:
            self._model = transcribe_cpp.Model(path, backend=backend)
        except transcribe_cpp.TranscribeError as exc:
            detail = f" ({_last_error[0]})" if _last_error else ""
            raise RuntimeError(f"{exc}{detail}") from exc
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
