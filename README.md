# dictate

Toggle-to-talk voice dictation: press a hotkey, speak, press it again, and the transcript is
on the clipboard. Runs locally: Qwen3-ASR on the GPU via llama.cpp (with hotwords). Other
engines (onnx-asr, transcribe.cpp; `uv sync --group bench`) can be added as profiles for
comparison with `dictate bench`.

```sh
sudo pacman -S llama-cpp ggml-vulkan   # for the default profile
uv sync
uv run dictate transcribe clip.wav
```

Optional `~/.config/dictate/config.toml`:

```toml
hotwords = ["papis", "papis-ask", "niche"]   # recognition context (default profile)

[replacements]                               # exact fixes, whole-word, case-insensitive
"Papis ask" = "papis-ask"
```

A profile-level `hotwords = ""` turns hotwords off for that profile.

**macOS (Apple Silicon, 14+):** copy this folder to the Mac and run `bash install-mac.sh`.
No Homebrew or sudo: it installs uv, llama.cpp (Metal) and `dictate` under your home folder,
checks itself on generated speech, and sets up two Shortcuts (toggle and cancel) for the
hotkeys. `bash install-mac.sh --uninstall` removes it again, keeping history and config.
`--model 1.7b` installs the larger Qwen3-ASR 1.7B (2.5 GB) instead of the 0.6B (1 GB). An
existing config gets the model added and its old copy kept as `config-before-1.7b.toml`.
Step-by-step instructions for someone who doesn't use the terminal: `mac/README.md`.

See `dictation_app_strategy.md` for the design and the model benchmark.
