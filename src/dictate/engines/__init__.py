from collections.abc import Callable
from pathlib import Path
from typing import Protocol


class Engine(Protocol):
    def transcribe(self, wav_path: Path) -> str: ...


def _onnx_asr(**options) -> Engine:
    from dictate.engines.onnx_asr import OnnxAsrEngine

    return OnnxAsrEngine(**options)


def _hf_ctc(**options) -> Engine:
    from dictate.engines.hf import CtcEngine

    return CtcEngine(**options)


def _hf_qwen3(**options) -> Engine:
    from dictate.engines.hf import Qwen3AsrEngine

    return Qwen3AsrEngine(**options)


def _transcribe_cpp(**options) -> Engine:
    from dictate.engines.transcribe_cpp import TranscribeCppEngine

    return TranscribeCppEngine(**options)


# Factories import lazily so the CLI starts without loading onnxruntime or torch.
ENGINES: dict[str, Callable[..., Engine]] = {
    "onnx-asr": _onnx_asr,
    "hf-ctc": _hf_ctc,
    "hf-qwen3": _hf_qwen3,
    "transcribe-cpp": _transcribe_cpp,
}

# Profile keys each engine accepts, so config typos fail at load rather than mid-dictation.
ENGINE_OPTIONS: dict[str, set[str]] = {
    "onnx-asr": {"model", "quantization"},
    "hf-ctc": {"model", "vad"},
    "hf-qwen3": {"model", "language", "vad"},
    "transcribe-cpp": {"model", "file", "backend", "vad"},
}
REQUIRED_OPTIONS: dict[str, set[str]] = {
    "hf-ctc": {"model"},
    "hf-qwen3": {"model"},
    "transcribe-cpp": {"model", "file"},
}


def load(engine: str, **options) -> Engine:
    try:
        factory = ENGINES[engine]
    except KeyError:
        raise ValueError(f"unknown engine {engine!r}; choose from {sorted(ENGINES)}") from None
    return factory(**options)
