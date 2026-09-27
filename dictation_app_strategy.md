# `dictate`: toggle-to-talk voice dictation for niri

Plan of record. It replaces the earlier fine-tuning brief.

## Context

There are two uses: speaking rough ideas and short replies to Claude Code and other agents instead of typing them, and recording your own thoughts. The workflow is the same for both: press **Mod+Shift+D**, talk, press **Mod+Shift+D** again, and the text lands on the clipboard. The history log keeps every transcript with a timestamp. The earlier brief assumed fine-tuning. We dropped that for v1.

**Requirements:** imperfect is fine, but **the model must not hallucinate** (invent text that wasn't said). That rules out autoregressive and LLM-based recognizers (the Whisper family, Voxtral, Gemini, Omnilingual-LLM), which are the ones that make up sentences during silence or noise. Non-autoregressive models (transducer/TDT, CTC) output only tokens tied to audio frames and don't have that failure mode.

**Model: Qwen3-ASR 0.6B (Q8_0 GGUF) via llama.cpp, behind a Silero VAD gate** (chosen by benchmark on the user's voice; see Model selection and Decision). Parakeet TDT 0.6B v2 was the placeholder default before the benchmark. Fine-tuning stays a later option. The history log quietly collects real data for it.

**Farsi (later, not v1).** English + Farsi does *not* cost the same as English only. No single hallucination-free model does both well: Parakeet v3/Canary support 25 European languages but not Farsi, and GigaAM Multilingual doesn't either (ru/en/kk/ky/uz). The best hallucination-free Farsi candidate is **Meta Omnilingual ASR CTC** (300M/1B, sherpa-onnx exports on Hugging Face, int8 available). It's CTC, so it doesn't hallucinate, but its output has no punctuation, its English is weaker than Parakeet's, and its Farsi quality is untested. So the plan is a **second model on a second hotkey**, not a replacement. Mixing languages mid-sentence stays out of scope. v1 keeps this cheap to add: engines come from named **profiles** in config, and `toggle` takes `--profile` (default `en`). Adding Farsi later means one new engine module (sherpa-onnx) plus one config block and one keybinding.

Machine: Ryzen 7 PRO 7840U, 58 GB RAM, Arch + niri (Wayland). `wl-copy`, `pw-record`, `notify-send`, `uv` and Python 3.14 are available. `wtype` is not installed, which is fine: v1 only copies to the clipboard.

## Model selection

The model is on hold until it's benchmarked on the user's voice (decided 2026-09-23). Open ASR Leaderboard results (Sep 19, 2026 CSV), ranked by the average WER on the columns that match accented, spontaneous speech (AMI, Earnings22, Voice Arena Monsoon, Voxpopuli):

| Model | Size | Decoder | AMI | E22 | Monsoon | Vox | Avg |
|---|---|---|---|---|---|---|---|
| Parakeet TDT 0.6B v3 | 0.6B | TDT | 9.4 | 5.8 | 4.1 | 3.2 | 5.65 |
| Parakeet TDT 0.6B v2 | 0.6B | TDT | 9.1 | 6.8 | 3.9 | 3.8 | 5.88 |
| Granite Speech 5.0 TurboCTC | 0.47B | CTC | 7.7 | 6.8 | 4.8 | 4.9 | 6.04 |
| Nemotron streaming 0.6B | 0.6B | RNNT | 8.8 | 9.4 | 4.4 | 2.4 | 6.28 |
| Qwen3-ASR 1.7B *(LLM decoder)* | 2B | AR | 8.3 | 5.8 | 3.5 | 2.9 | 5.12 |
| Whisper large-v3-turbo *(AR)* | 0.8B | AR | 13.9 | 8.1 | 4.8 | 7.0 | 8.44 |

Shortlist to benchmark: Parakeet v3, Parakeet v2, Granite TurboCTC, and Qwen3-ASR 0.6B (a control, to measure hallucination rather than assume it).

Criteria, in priority order:
1. **No hallucination** on silence, noise and pause clips (hard requirement).
2. **WER on the user's own recordings.** The leaderboard only narrows the list.
3. **Latency on this CPU**: under 3 s after stop for a 60 s clip.
4. **Punctuation and casing quality**, which matters for thought notes.
5. **Fine-tunability**:
   - Parakeet: NeMo scripts or adapters, then ONNX export back into onnx-asr. Best path.
   - Granite CTC: HF Trainer. Easiest to train, but needs a different runtime.
   - Qwen3-ASR: LoRA, with a risk of more hallucination on small data.
   - Nemotron: NeMo, under a restrictive license.
6. **Runtime weight and license.**

The history log (text + audio) doubles as the future fine-tuning dataset.

## Decision (2026-09-25)

Default: **Qwen3-ASR 0.6B (Q8_0 GGUF) on the Radeon 780M via llama.cpp**, with hotwords as context and a replacement list. No built-in fallback (removed 2026-09-25 by choice); a Parakeet profile can be added in the config if ever needed, e.g. `engine = "transcribe-cpp"` with `handy-computer/parakeet-tdt-0.6b-v3-gguf`.

GPU benchmark on the user's 13 clips (8.9 min; references corrected by the user, drafted by Qwen3, so a small bias toward it remains). Rows are transcribe.cpp unless noted:

| Model (≤1.5B, GPU) | WER | Inserted words | Hallucinated on no-speech | Time per 60 s | RAM + GPU memory |
|---|---|---|---|---|---|
| **Qwen3-ASR 0.6B, llama.cpp + hotwords (shipped default)** | **2.9%** | 8 | 0/3 | 2.5 s | ~2.2 GB |
| Qwen3-ASR 0.6B, llama.cpp, no hotwords | 4.3% | 7 | 0/3 | 2.4 s | ~2.2 GB |
| Qwen3-ASR 0.6B | 3.8% | 3 | 0/3 | 1.8 s | ~1.4 GB |
| MOSS 0.9B | 4.9% | 9 | 0/3 | 4.9 s | |
| Parakeet TDT v3 | 5.5% | 13 | 0/3 | 0.9 s | ~0.95 GB |
| Granite TurboCTC | 8.3% | 9 | 0/3 | 1.2 s | |
| Nemotron streaming | 10.1% | 3 | 0/3 | 0.8 s | |

Hotwords (Qwen3 only) fixed the vocabulary no model got unaided ("papis", "niche"). The shared Silero VAD gate is what prevents hallucination on silence for every model; without it Qwen3 looped for 13,000 tokens on background noise. llama-server starts per dictation (~1 s with the model cached) and holds nothing between dictations.

### 0.6B vs 1.7B and hotword lessons (2026-09-25, evening)

On the user's 13 clips (llama.cpp, GPU; references drafted by the 0.6B model, so a slight bias
toward it):

| Setup | WER | Inserted words | No-speech hallucinations | Time per 60 s |
|---|---|---|---|---|
| **0.6B + hotwords (default)** | **3.4%** | 10 | 0/3 | 3.5 s |
| 0.6B, no hotwords | 4.3% | 7 | 0/3 | 3.4 s |
| 1.7B + hotwords | 4.1% | 6 | 0/3 | 6.5 s |
| 1.7B, no hotwords | 5.8% | 9 | 0/3 | 6.3 s |

For the user, 1.7B is slower and not more accurate, so the default stays 0.6B.

On one 58 s recording by his wife (a political philosopher), the reference phrases were
"digipolitical as a coined word", "epistemic apparatus" and "See how it did":
- The 1.7B model heard her general speech better ("epistemic apparatus", "See how it did").
- Only the 0.6B model, given a **short** list of her coinages, produced "digipolitical". The
  1.7B model ignored the hint.
- A long 87-term list diluted the hint: the 0.6B produced "digital-political".

Lessons:
- The best model is speaker-dependent; benchmark per person.
- Hotwords help every model. Keep the list short and made of genuinely unusual words.
- Use replacements for recurring errors ("coin board" -> "coined word").
- Fine-tuning has little headroom for the user at 3.4%. It could help her more (accent,
  coinages), but the cost is 1-2 h of corrected speech. A `dictate fix` correction command
  would build that dataset while suggesting hotwords and replacements.

Next steps agreed:
1. A separate config file for her (`DICTATE_CONFIG`).
2. `dictate fix`.
3. Her 10-15 clips, to decide 0.6B vs 1.7B for her.

## Language: Python

- The inference work runs in onnxruntime (C++) whatever the language, so Python adds almost no overhead on the hot path.
- (Written before the model choice; the runtime now needs only numpy + onnxruntime, and onnx-asr is bench-only.) **`onnx-asr`** (MIT; deps are numpy + onnxruntime, no torch) already implements Parakeet v2/v3, Canary, Whisper and Silero VAD, including mel preprocessing and decoding. Switching models is one string. Rust (`ort`, sherpa-rs) or Go would mean reimplementing or binding that pipeline. That's weeks of work for a startup-time gain that the "load while recording" design already hides.
- It matches the dotfiles conventions: `capture-ocr` is Python, and CLIs install via `uv tool`.
- Rust would be the choice later only if this became a distributable GUI app (the way Handy is). Nothing in v1 needs it.

Checked: onnxruntime 1.30 ships cp314 wheels. onnx-asr 0.12.0 excludes some onnxruntime versions, and uv resolves that. `requires-python = ">=3.12"`; `.python-version` pins 3.14, the only version tested.

## Architecture

One CLI with no long-running daemon. The diagram shows Linux; on macOS the recorder is `python -m dictate.record` (sounddevice), the clipboard `pbcopy` and notifications `osascript`, installed by `install-mac.sh`. The first press starts a detached **session process**. The second press sends it a signal.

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
- **VAD always on** (Silero; since 2026-09-26 run directly on onnxruntime in `engines/vad.py`, ported from onnx-asr with identical segments; onnx-asr is now bench-only), splitting only at pauses of 1.5 s or more, with 60 s segments at most. Every segment gets its own casing and final period, so the library default (split at 100 ms) broke sentences apart. Parakeet handled 112 s in one call, but capping segments bounds memory for long rambles. VAD also trims silence.
- **Concurrency**: `toggle` takes an `fcntl.flock` on `$XDG_RUNTIME_DIR/dictate/lock` so a double-tap can't start two sessions. A stale pidfile (the pid is dead or isn't `dictate`) gets cleaned up and treated as "no session".
- **Safety**: `max_seconds` (default 600) auto-stops and transcribes. Every failure goes to `notify(..., urgency="critical")` because a keybinding has no terminal to show errors.
- **Notifications** reuse the `capture-ocr` pattern (`~/dotfiles/bash/capture-ocr`, `notify()`): best-effort, never raises, `x-canonical-private-synchronous` hint so each state replaces the previous popup. Note: `mic-notify` will also show "Microphone active/released". Live with it for v1 and decide after real use.

### Engine abstraction

```python
class Engine(Protocol):
    def transcribe(self, wav_path: Path) -> str: ...
```
The runtime backend is `LlamaCppEngine` (`engine = "llama-cpp"`): it starts `llama-server` per dictation, feeds it the Silero VAD segments, and passes the hotwords as context. `onnx-asr`, `transcribe-cpp`, `hf-ctc` and `hf-qwen3` are bench-only engines (`uv sync --group bench` / `bench-hf`). A new backend is one module plus a registry entry. Config maps profile names to backend and model:

```toml
[profiles.en]            # built-in default; the file itself is optional
engine = "llama-cpp"
model = "ggml-org/Qwen3-ASR-0.6B-GGUF"
file = "Qwen3-ASR-0.6B-Q8_0.gguf"
mmproj = "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"
revision = "928ab958…"   # plus sha256 / mmproj_sha256: the tested files, byte for byte
# another model drops the inherited pins
```
`dictate toggle --profile fa` and `dictate transcribe FILE --profile X` let you compare models directly on history WAVs.

## Project layout (`~/projects/audio_text`, git init)

```
pyproject.toml            # name "dictate", script dictate = "dictate.cli:main"; deps: numpy, onnxruntime, sounddevice (macOS only)
src/dictate/
  cli.py                  # toggle | cancel | status | history [-n] | transcribe FILE | bench | _session (hidden)
  session.py              # session lifecycle: pidfile, signals, orchestration, keeping failed audio
  recorder.py             # recorder wrapper: pw-record on Linux, dictate.record on macOS
  record.py               # macOS recorder process (sounddevice)
  engines/__init__.py     # Engine protocol + registry/load()
  engines/llama_cpp.py    # Qwen3-ASR via llama-server (runtime default)
  engines/vad.py          # Silero VAD on onnxruntime (the anti-hallucination gate)
  engines/hub.py          # small pinned Hugging Face downloader (stdlib)
  engines/audio.py        # WAV reading
  engines/onnx_asr.py, transcribe_cpp.py, hf.py   # bench-only engines
  bench.py                # WER benchmark over a folder of clips
  text.py                 # replacements
  desktop.py              # notifications and clipboard (Linux and macOS)
  history.py              # ~/.local/share/dictate/YYYY-MM-DD/{history.jsonl, "YYYY-MM-DD HH.MM".wav + .txt}; the Mac config uses ~/Dictations
  config.py               # tomllib; ~/.config/dictate/config.toml, all keys optional
install-mac.sh, mac/      # no-Homebrew, no-sudo Mac installer and her starting config
tests/                    # pytest with fake recorder/engine; no mic or model needed
```

Config keys (all optional): `profiles.<name>.{engine,model,file,mmproj,revision,sha256,mmproj_sha256,hotwords,vad}`, `hotwords`, `replacements`, `max_seconds`, `keep_audio` (default **true**: the user chose to keep text + audio, about 2 MB/min), `history_dir`.

Clipboard: pipe the text into `wl-copy` on stdin (it forks its own server, so don't wait on it with a pipe left open). Paste with Ctrl+Shift+V in foot.

## Implementation order (v1, done)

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
