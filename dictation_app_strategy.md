# `dictate`: toggle-to-talk voice dictation for niri

Plan of record. It replaces the earlier fine-tuning brief.

## Context

There are two uses: speaking rough ideas and short replies to Claude Code and other agents instead of typing them, and recording your own thoughts. The workflow is the same for both: press **Mod+Shift+D**, talk, press **Mod+Shift+D** again, and the text lands on the clipboard. The history log keeps every transcript with a timestamp. The earlier brief assumed fine-tuning. We dropped that for v1.

**Requirements:** imperfect is fine, but **the model must not hallucinate** (invent text that wasn't said). That rules out autoregressive and LLM-based recognizers (the Whisper family, Voxtral, Gemini, Omnilingual-LLM), which are the ones that make up sentences during silence or noise. Non-autoregressive models (transducer/TDT, CTC) output only tokens tied to audio frames and don't have that failure mode.

**v1 model: NVIDIA Parakeet TDT 0.6B v2** (English, with punctuation and casing, fast on CPU, TDT decoder). Fine-tuning stays a later option. The history log quietly collects real data for it.

**Farsi (later, not v1).** English + Farsi does *not* cost the same as English only. No single hallucination-free model does both well: Parakeet v3/Canary support 25 European languages but not Farsi, and GigaAM Multilingual doesn't either (ru/en/kk/ky/uz). The best hallucination-free Farsi candidate is **Meta Omnilingual ASR CTC** (300M/1B, sherpa-onnx exports on Hugging Face, int8 available). It's CTC, so it doesn't hallucinate, but its output has no punctuation, its English is weaker than Parakeet's, and its Farsi quality is untested. So the plan is a **second model on a second hotkey**, not a replacement. Mixing languages mid-sentence stays out of scope. v1 keeps this cheap to add: engines come from named **profiles** in config, and `toggle` takes `--profile` (default `en`). Adding Farsi later means one new engine module (sherpa-onnx) plus one config block and one keybinding.

Machine: Ryzen 7 PRO 7840U, 58 GB RAM, Arch + niri (Wayland). `wl-copy`, `pw-record`, `notify-send`, `uv` and Python 3.14 are available. `wtype` is not installed, which is fine: v1 only copies to the clipboard.

## Language: Python

- The inference work runs in onnxruntime (C++) whatever the language, so Python adds almost no overhead on the hot path.
- **`onnx-asr`** (MIT; deps are numpy + onnxruntime, no torch) already implements Parakeet v2/v3, Canary, Whisper and Silero VAD, including mel preprocessing and decoding. Switching models is one string. Rust (`ort`, sherpa-rs) or Go would mean reimplementing or binding that pipeline. That's weeks of work for a startup-time gain that the "load while recording" design already hides.
- It matches the dotfiles conventions: `capture-ocr` is Python, and CLIs install via `uv tool`.
- Rust would be the choice later only if this became a distributable GUI app (the way Handy is). Nothing in v1 needs it.

Checked: onnxruntime 1.30 ships cp314 wheels. onnx-asr 0.12.0 excludes some onnxruntime versions, and uv resolves that. `requires-python = ">=3.12"`; `.python-version` pins 3.14, the only version tested.

## Architecture

One CLI with no long-running daemon. The first press starts a detached **session process**. The second press sends it a signal.

```
press 1: dictate toggle ──no live session──▶ spawn `dictate _session` (start_new_session=True), exit
           session: write pidfile → start pw-record → load model in a thread → notify "Recording…"
           → wait for a signal or the max-duration timer
press 2: dictate toggle ──live session──▶ SIGUSR1 to session pid, exit
           session: SIGINT pw-record (finalizes the WAV) → join the model thread → transcribe
           → wl-copy → append to history → notify "Copied: <first words…>" → remove pidfile
cancel:  dictate cancel ──▶ SIGUSR2 → stop recording, discard, notify "Cancelled"
```

Key decisions:
- **The model loads while you speak.** No RAM is held when idle, and the load latency is hidden behind talking time.
- **Recording uses `pw-record`**: `--rate 16000 --channels 1 --format s16` to a WAV in `$XDG_RUNTIME_DIR/dictate/`. There's no Python audio dependency (no PortAudio), and it's the same PipeWire stack the machine already uses.
- **VAD always on** (`onnx_asr.load_vad("silero")` + `.with_vad()`), splitting only at pauses of 1.5 s or more, with 60 s segments at most. Every segment gets its own casing and final period, so the library default (split at 100 ms) broke sentences apart. Parakeet handled 112 s in one call, but capping segments bounds memory for long rambles. VAD also trims silence.
- **Concurrency**: `toggle` takes an `fcntl.flock` on `$XDG_RUNTIME_DIR/dictate/lock` so a double-tap can't start two sessions. A stale pidfile (the pid is dead or isn't `dictate`) gets cleaned up and treated as "no session".
- **Safety**: `max_seconds` (default 600) auto-stops and transcribes. Every failure goes to `notify(..., urgency="critical")` because a keybinding has no terminal to show errors.
- **Notifications** reuse the `capture-ocr` pattern (`~/dotfiles/bash/capture-ocr`, `notify()`): best-effort, never raises, `x-canonical-private-synchronous` hint so each state replaces the previous popup. Note: `mic-notify` will also show "Microphone active/released". Live with it for v1 and decide after real use.

### Engine abstraction

```python
class Engine(Protocol):
    def transcribe(self, wav_path: Path) -> str: ...
```
v1 has one backend, `OnnxAsrEngine(model="nemo-parakeet-tdt-0.6b-v2", quantization="int8", vad=True)`. A new backend (e.g. sherpa-onnx for Omnilingual Farsi) is one module plus a registry entry. Config maps profile names to backend and model:

```toml
[profiles.en]            # built-in default; the file itself is optional
engine = "onnx-asr"
model = "nemo-parakeet-tdt-0.6b-v2"
quantization = "int8"
# later: [profiles.fa] engine = "sherpa-onnx", model = "<omnilingual ctc dir>"
```
`dictate toggle --profile fa` and `dictate transcribe FILE --profile X` let you compare models directly on history WAVs.

## Project layout (`~/projects/audio_text`, git init)

```
pyproject.toml            # name "dictate", script dictate = "dictate.cli:main"; deps: onnx-asr[cpu,hub]
src/dictate/
  cli.py                  # argparse: toggle [--profile] | cancel | status | transcribe FILE [--profile] | _session (hidden)
  session.py              # session lifecycle: pidfile, signals, orchestration
  recorder.py             # pw-record subprocess wrapper
  engines/__init__.py     # Engine protocol + registry/load()
  engines/onnx_asr.py     # Parakeet via onnx-asr (+ VAD)
  notify.py               # notify-send wrapper (capture-ocr style)
  history.py              # ~/.local/share/dictate/YYYY-MM-DD/<ts>.{wav,txt} + meta.jsonl
  config.py               # tomllib; ~/.config/dictate/config.toml, all keys optional
tests/                    # pytest with fake recorder/engine; no mic or model needed
```

Config keys (all optional): `profiles.<name>.{engine,model,quantization}`, `max_seconds`, `keep_audio` (default **true**: the user chose to keep text + audio, about 2 MB/min), `history_dir`.

Clipboard: pipe the text into `wl-copy` on stdin (it forks its own server, so don't wait on it with a pipe left open). Paste with Ctrl+Shift+V in foot.

## Implementation order

1. `pyproject.toml`, the engine module, and `dictate transcribe FILE`. Check Parakeet on a recorded clip (short and more than 60 s) before building anything else.
2. Recorder + session + toggle/cancel/status, then test by hand from a terminal.
3. History + config.
4. Unit tests: stale-pidfile handling, lock contention, the signal paths (stop/cancel/timeout) with fake recorder/engine.
5. `uv tool install --editable .` → `~/.local/bin/dictate`.
6. Dotfiles, on branch `add-dictate-bind` and following `niri/AGENTS.md`: add to `niri/config.kdl` next to the other spawn bindings
   `Mod+Shift+D hotkey-overlay-title="Dictate (toggle)" { spawn "dictate" "toggle"; }`
   and optionally `Mod+Shift+Escape { spawn "dictate" "cancel"; }` (confirm it's free first). Run `niri validate`.

Commits have no Co-Authored-By or AI-attribution trailer (global CLAUDE.md).

## Verification

- `uv run dictate transcribe sample.wav`: correct text for a 10 s clip and a 90 s clip (proves VAD segmentation works). Log the load time and the transcription time.
- Hallucination check: transcribe 30 s of pure room tone and a clip with long pauses. Expected output: empty for the room tone, no invented text for the pauses.
- From a terminal: `dictate toggle`, speak, `dictate toggle`. `wl-paste` shows the text, and the notifications appear in order.
- Double-tap `toggle` quickly: only one session. `kill -9` the session, then `toggle`: the stale pidfile is recovered.
- `dictate cancel` discards the recording and leaves the clipboard unchanged. Set `max_seconds=5` in config to test the auto-stop.
- `uv run pytest` passes.
- After the niri bind: `niri validate` passes. Mod+Shift+D works end to end, pasting into Claude Code in foot.
- First run downloads the model (about 600 MB, or less with int8). Run `dictate transcribe` once before the first hotkey use so the first toggle isn't slow.
