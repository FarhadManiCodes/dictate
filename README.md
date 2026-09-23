# dictate

Toggle-to-talk voice dictation: press a hotkey, speak, press it again, and the transcript is
on the clipboard. Runs locally on CPU with NVIDIA Parakeet TDT via
[onnx-asr](https://github.com/istupakov/onnx-asr).

```sh
uv sync
uv run dictate transcribe clip.wav
```

See `dictation_app_strategy.md` for the design.
