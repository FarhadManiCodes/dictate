# dictate

Toggle-to-talk voice dictation: press a hotkey, speak, press it again, and the transcript is
on the clipboard. Runs locally: Qwen3-ASR on the GPU via llama.cpp (with hotwords). Other
engines (onnx-asr, transcribe.cpp) can be added as profiles in the config.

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
See `dictation_app_strategy.md` for the design and the model benchmark.
