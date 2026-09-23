from collections.abc import Callable
from pathlib import Path
from typing import Protocol


class Engine(Protocol):
    def transcribe(self, wav_path: Path) -> str: ...


def _onnx_asr(**options) -> Engine:
    from dictate.engines.onnx_asr import OnnxAsrEngine

    return OnnxAsrEngine(**options)


# Factories import lazily so the CLI starts without loading onnxruntime.
ENGINES: dict[str, Callable[..., Engine]] = {"onnx-asr": _onnx_asr}


def load(engine: str, **options) -> Engine:
    try:
        factory = ENGINES[engine]
    except KeyError:
        raise ValueError(f"unknown engine {engine!r}; choose from {sorted(ENGINES)}") from None
    return factory(**options)
