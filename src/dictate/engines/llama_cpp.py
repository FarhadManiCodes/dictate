"""Qwen3-ASR (or another llama.cpp audio model) through a private `llama-server` on the GPU.

The server lives as long as the engine: each dictation starts one (about a second with the
model cached) and nothing stays resident. Hotwords go in as the system prompt, which
Qwen3-ASR uses as recognition context.

Qwen3-ASR names a language for each segment before it writes the text, and on short or unclear
audio (a foreign word in an English sentence) it can pick a wrong one and write that language.
With `language` set, a segment named as another language is asked again with the language
fixed; a segment it calls "None" (no speech) stays empty.
"""

import base64
import contextlib
import io
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

import numpy as np

from dictate.engines import hub
from dictate.engines.audio import SAMPLE_RATE, read_wav
from dictate.engines.vad import SpeechSegmenter

STARTUP_TIMEOUT = 60.0
# Without VAD, audio is cut into windows this long; a window's prompt must fit the context.
WINDOW_SECONDS = 60
PREFIX = re.compile(r"^\s*language ([^<]*)<asr_text>")
NO_SPEECH = "none"


def _parse(content: str) -> tuple[str | None, str]:
    """The language Qwen3-ASR named (lowercase; None if it named none) and the text after it."""
    named = PREFIX.match(content)
    if named is None:
        return None, content.strip()
    return named.group(1).strip().lower(), content[named.end() :].strip()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wav_bytes(audio: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


# The system bash (3.2 on macOS), not whichever comes first on PATH.
BASH = "/bin/bash"


def supervised(command: str, parent: int) -> str:
    """A bash script that runs `command` and stops it when `parent` exits, or itself ends.

    The engine is built in a loader thread, so PR_SET_PDEATHSIG (which fires when the
    creating *thread* exits) can't tie the server to us. SIGKILL, because the session
    blocks SIGTERM and children inherit that mask; the server has nothing to flush.
    Polling, since macOS has bash 3.2 (no `wait -n`) and a BSD tail (no --pid).
    Exits with the command's status (128 + signal if it was killed).
    """
    return (
        f"{command} & child=$!; "
        f"while kill -0 {parent} && kill -0 $child; do sleep 0.5; done 2>/dev/null; "
        "kill -KILL $child 2>/dev/null; wait $child"
    )


class LlamaCppEngine:
    def __init__(
        self,
        model: str,
        file: str,
        mmproj: str,
        revision: str | None = None,
        sha256: str | None = None,
        mmproj_sha256: str | None = None,
        hotwords: str = "",
        vad: str = "on",
        language: str = "auto",
    ):
        if vad not in ("on", "off"):
            raise ValueError(f"vad must be 'on' or 'off', not {vad!r}")
        binary = shutil.which("llama-server")
        if binary is None:
            raise RuntimeError("llama-server not found on PATH")
        self._hotwords = hotwords.strip()
        self._language = self._normalize_language(language)
        self._segmenter = SpeechSegmenter() if vad == "on" else None
        self._port = _free_port()
        # Any local user can reach a localhost port; the key keeps the server ours.
        self._key = secrets.token_urlsafe(16)
        model_path, mmproj_path = (
            hub.fetch(model, file, revision, sha256),
            hub.fetch(model, mmproj, revision, mmproj_sha256),
        )
        self._log = tempfile.TemporaryFile()  # noqa: SIM115 - lives as long as the server
        # --cache-ram 0: no prompt cache. Each request is new audio, so caching it only cost
        # ~0.5 s per minute of speech and ~800 MB of RAM (measured on 13 clips, same WER).
        server = shlex.join([
            binary, "-m", model_path, "--mmproj", mmproj_path,
            "-ngl", "99", "-c", "4096", "-np", "1", "--cache-ram", "0",
            "--host", "127.0.0.1", "--port", str(self._port),
        ])  # fmt: skip
        self._closed = False
        self._server = subprocess.Popen(
            [BASH, "-c", supervised(server, os.getpid())],
            stdin=subprocess.DEVNULL, stdout=self._log, stderr=self._log,
            start_new_session=True,
            # Via the environment, not argv: /proc/<pid>/cmdline is readable by all users.
            env={**os.environ, "LLAMA_API_KEY": self._key},
        )  # fmt: skip
        try:
            self._wait_ready()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _normalize_language(language: str) -> str | None:
        """The language to hold the output to, or None for "auto" (the model's own choice)."""
        language = language.strip()
        return None if language.lower() in ("", "auto") else language.title()

    def _url(self, path: str) -> str:
        return f"http://127.0.0.1:{self._port}{path}"

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            if self._server.poll() is not None:
                self._log.seek(0)
                lines = self._log.read().decode(errors="replace").strip().splitlines()
                tail = [line for line in lines if not line.startswith("bash:")][-3:]
                code = self._server.returncode
                how = f"killed by signal {code - 128}" if code > 128 else f"status {code}"
                raise RuntimeError(f"llama-server exited ({how}): " + " | ".join(tail))
            try:
                with urllib.request.urlopen(self._url("/health"), timeout=1) as r:
                    if r.status == 200:
                        return
            except urllib.error.HTTPError as exc:  # 503 while the model loads
                exc.close()
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(0.1)
        raise RuntimeError(f"llama-server not ready after {STARTUP_TIMEOUT:.0f}s")

    def _ask(self, audio: np.ndarray, prefill: str | None = None) -> str:
        messages = [{"role": "system", "content": self._hotwords}] if self._hotwords else []
        messages.append({"role": "user", "content": [{
            "type": "input_audio",
            "input_audio": {"data": base64.b64encode(_wav_bytes(audio)).decode(), "format": "wav"},
        }]})  # fmt: skip
        if prefill:  # the server continues a final assistant message, so this fixes the language
            messages.append({"role": "assistant", "content": prefill})
        # The cap stops an autoregressive runaway; ~4 tokens/s of speech, with headroom.
        body = {"messages": messages, "temperature": 0,
                "max_tokens": 64 + int(audio.size / SAMPLE_RATE * 8)}  # fmt: skip
        request = urllib.request.Request(
            self._url("/v1/chat/completions"),
            json.dumps(body).encode(),
            {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as r:
                choice = json.load(r)["choices"][0]
                content, finish = (
                    choice["message"].get("content") or "",
                    choice.get("finish_reason"),
                )
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise RuntimeError(f"llama-server: {exc} {detail}") from None
        except OSError as exc:  # connection reset, timeout: the server, not the input
            raise RuntimeError(f"llama-server request failed: {exc}") from None
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError(f"llama-server sent an unexpected answer: {exc!r}") from None
        if finish == "length":
            raise RuntimeError("llama-server hit the output limit; transcript would be truncated")
        return content

    def _transcribe(self, audio: np.ndarray) -> str:
        label, text = _parse(self._ask(audio))
        # Only text in the wrong language is asked again: where the model heard nothing
        # (no text, or "None"), forcing a language would make it invent words.
        if self._language and text and label not in (None, NO_SPEECH, self._language.lower()):
            # The retry is an improvement; if it fails the first answer stands.
            with contextlib.suppress(RuntimeError):
                _, text = _parse(self._ask(audio, f"language {self._language}<asr_text>"))
        return text

    def transcribe(self, wav_path: Path) -> str:
        audio = read_wav(wav_path)
        if audio.size == 0:
            return ""
        if self._segmenter is None:
            step = WINDOW_SECONDS * SAMPLE_RATE
            chunks = (audio[i : i + step] for i in range(0, audio.size, step))
        else:
            chunks = self._segmenter.segments(audio, SAMPLE_RATE)
        return " ".join(filter(None, (self._transcribe(c) for c in chunks)))

    def close(self) -> None:
        if self._closed:  # once reaped, the group id could be reused by another process
            return
        self._closed = True
        # Unconditional: the server may outlive its supervisor if bash was killed alone.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self._server.pid, signal.SIGKILL)
        self._server.wait()
        self._log.close()

    def __del__(self) -> None:
        if hasattr(self, "_server"):
            self.close()
