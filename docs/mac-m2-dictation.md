# Dictation on an M2 Mac (English only)

Research from 2026-09-25, for setting up local dictation on an Apple Silicon M2. Prices and
some claims come from third-party or competitor blogs; those are marked *unverified*.

## Recommendation

**Install [VoiceInk](https://github.com/beingpax/VoiceInk), choose the Parakeet v2 model, and
set toggle mode.**

- Fully offline by default; open source (GPLv3). Free if built from source, or a one-time
  $25 license (1 Mac) *(price from a review, unverified)*.
- Native Mac app that runs Parakeet on the Neural Engine (via FluidAudio): fast and
  battery-friendly.
- Searchable history with audio, a personal dictionary and word replacements. Version 1.20
  added "smarter custom vocabulary" for Parakeet; whether that is real acoustic boosting is
  likely but *unconfirmed*.
- Parakeet doesn't invent text on silence, and VoiceInk uses Silero VAD in front of it (the
  same silence filter as `dictate`).
- Needs macOS 14 or 15 (sources disagree). Actively maintained (1.31 in September 2026).

Parakeet **v2** rather than v3: it's English-only and slightly more accurate for English.

## Free alternatives

| App | Notes |
|---|---|
| [Handy](https://github.com/cjpais/Handy) (MIT) | Built on transcribe.cpp, the engine `dictate` uses. Custom words are only find-and-replace after transcription. A June 2026 review from a competitor mentions 2–5 s delays and clipped first words. Its Qwen3 option had a 256-token cap that broke recordings over ~30–60 s; *not known if fixed*. |
| [MacParakeet](https://github.com/moona3k/macparakeet) (GPL) | Similar to VoiceInk (Parakeet on the Neural Engine); vocabulary is replacement-only. Needs macOS 14.2+. |
| [Spokenly](https://spokenly.app/pricing) | Closed source, but local models are free with no account. Custom dictionary plus replacements. |

## Avoid

- **Any Whisper model, in any app**: prone to inventing text on silence or noise.
- **Wispr Flow**: cloud-only; audio goes to AWS and AI subprocessors ($15/month).
- **Apple's built-in dictation**: less accurate, no custom vocabulary, and macOS 27's
  "advanced dictation" needs an M3 with 12 GB+.
- **Superwhisper**: closed source, and its lifetime price reportedly jumped this year
  *(unverified)*.
- **MacWhisper**: mainly a file-transcription app; dictation is secondary.

## RAM

8 GB is enough for Parakeet or Qwen3-ASR 0.6B with a browser open. Qwen3-ASR 1.7B or large
Whisper models get tight on 8 GB; 16 GB is comfortable for everything.

## Before choosing: test on her voice

Accuracy on accented speech differs from person to person, and on your voice the ranking
didn't match the leaderboard. The same method works for her:

1. She records about 10–15 clips of normal dictation plus 3 of no speech (silence, typing,
   background), as in the recording guide used for `samples/`.
2. Put them in a separate folder (e.g. `samples-her/`, git-ignored like `samples/`), draft
   references with `dictate bench samples-her --draft-refs parakeet`, and have her correct them.
3. Run `dictate bench samples-her --profile parakeet --profile en` to compare Parakeet and
   Qwen3-ASR on her voice.

## Do it yourself instead (porting `dictate`)

Most of it carries over: the engines, VAD, history, config, replacements and bench. llama.cpp
(`brew install llama.cpp`, Metal) and transcribe.cpp (Metal) both run on Apple Silicon.
[mlx-qwen3-asr](https://github.com/moona3k/mlx-qwen3-asr/) runs Qwen3-ASR with hotwords
natively. Four Linux-specific parts need macOS equivalents:

| Linux | macOS |
|---|---|
| `pw-record` | `sounddevice` (PortAudio) or `ffmpeg -f avfoundation` |
| `wl-copy` | `pbcopy` (plus a simulated ⌘V to paste) |
| `notify-send` | `osascript -e 'display notification …'` or `terminal-notifier` |
| niri keybinding | Hammerspoon, skhd, Raycast or a Shortcuts keyboard shortcut |

macOS also needs Microphone permission (and Accessibility permission to auto-paste) for
whatever launches the script. For a non-technical user, that friction is a good reason to
prefer a packaged app.

## Open questions

1. How much RAM does her M2 have (8, 16 or 24 GB), and which macOS version?
2. Is a one-time $25 fine, or should it be free?
3. Roughly how many custom terms does she need?
4. Test on her voice first (see above)?

## Sources

- [VoiceInk](https://github.com/beingpax/VoiceInk) and
  [App Store listing](https://apps.apple.com/us/app/voiceink-ai-dictation/id6751431158)
- [Handy](https://github.com/cjpais/Handy) and [releases](https://github.com/cjpais/Handy/releases)
- [MacParakeet](https://github.com/moona3k/macparakeet)
- [FluidAudio custom vocabulary](https://docs.fluidinference.com/asr/custom-vocabulary)
- [Parakeet vs Whisper vs Nemotron](https://openwhispr.com/blog/parakeet-vs-whisper-vs-nemotron)
- [Apple Speech vs Whisper benchmark](https://whispernotes.app/blog/apple-speech-vs-whisper)
- [macOS 27 requirements](https://everymac.com/mac-answers/macos-27-golden-gate-faq/macos-golden-gate-macos-27-compatbility-list-system-requirements.html)
- [Wispr Flow review](https://www.getvoibe.com/resources/wispr-flow-review/)
- [Superwhisper pricing](https://spokenly.app/blog/superwhisper-pricing) *(competitor blog)*
- [mlx-qwen3-asr](https://github.com/moona3k/mlx-qwen3-asr/)
