# Dictation on an M2 Mac (English only)

Research from 2026-09-25, for setting up local dictation on an Apple Silicon M2. Prices and
some claims come from third-party or competitor blogs; those are marked *unverified*.

> **Update (2026-09-26):** we went with porting `dictate` itself: see `install-mac.sh` and
> the README. The research below is kept for reference.

## Recommendation

**Install [VoiceInk](https://github.com/beingpax/VoiceInk), choose the Parakeet v2 model, and
set toggle mode.**

- Fully offline by default; open source (GPLv3). Free if built from source, or a one-time
  $25 license (1 Mac) *(price from a review, unverified)*.
- Native Mac app that runs Parakeet on the Neural Engine (via FluidAudio): fast and
  battery-friendly.
- Searchable history with audio, a personal dictionary and word replacements. Its Vocabulary
  doesn't steer Parakeet; only the word replacements and the optional AI Enhancement use it
  (checked in the source; see "Her own vocabulary").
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
   (A `parakeet` profile has to be defined in the config first, and needs `uv sync --group bench`.)
3. Run `dictate bench samples-her --profile parakeet --profile en` to compare Parakeet and
   Qwen3-ASR on her voice.

## Her own vocabulary (philosophy, political science)

VoiceInk's **Dictionary** holds two lists:
- **Vocabulary**: terms to recognise. Several can be pasted at once, separated by commas. The
  whole dictionary can be exported and imported as JSON, which makes it easy to keep one list
  and move it between Macs.
- **Word Replacements**: fixed corrections for recurring mistakes, like `dictate`'s
  `[replacements]`. A Quick Add shortcut adds either kind while dictating.

**Checked in VoiceInk's source (v2.20):** Vocabulary does **not** reach Parakeet. The
FluidAudio (Parakeet) transcription service never reads it. Vocabulary is used only by the
cloud providers, the local Whisper models (as a prompt), and the optional **AI Enhancement**
step, where an LLM (local via Ollama, or cloud) rewrites the transcript. So with local
Parakeet:
- **Word Replacements always apply** after transcription, whatever the model.
- **Vocabulary helps only with AI Enhancement on**. That adds a step and a small risk of the
  LLM changing her wording.
- Whisper would use the vocabulary directly, but it's the model family prone to inventing
  text on silence.

**Importing** `docs/voiceink/philosophy-political-theory.json` (needs VoiceInk **v2.20+**;
dictionary import was merged on 2026-09-15):
1. Dictionary → gear icon ("Dictionary Settings") → Import Dictionary → Import.
2. In the preview, choose **Merge** (the default). It keeps her entries and skips duplicates
   or conflicts. **Replace** would wipe her current dictionary.

That matters for her field, which is heavy on what speech models get wrong:
- **names:** Habermas, Foucault, Arendt, Rawls
- **German and French terms:** Dasein, Weltanschauung, raison d'état
- **Greek terms:** eudaimonia, phronesis
- **coined words:** securitization, governmentality

Test with her list:
1. She writes her terms (about 50–200) and records 10–15 clips that use them, plus 3
   no-speech clips.
2. Compare on her voice:
   - `dictate` with her terms as `hotwords` (Qwen3; hotwords fixed this kind of term for the
     user),
   - plain Parakeet with the word replacements,
   - Parakeet with AI Enhancement and her Vocabulary.
3. Since VoiceInk's vocabulary doesn't steer Parakeet, if (1) clearly wins, Qwen3 with hotwords on a Mac is possible
   but less polished: [mlx-qwen3-asr](https://github.com/moona3k/mlx-qwen3-asr/) or llama.cpp
   on Metal.

Sources: [Vocabulary](https://tryvoiceink.com/docs/vocabulary),
[Word Replacements](https://tryvoiceink.com/docs/word-replacements),
[JSON import/export (PR #937)](https://github.com/Beingpax/VoiceInk/pull/937).

## Qwen3-ASR on her Mac (16 GB RAM)

16 GB fits Qwen3-ASR 0.6B easily and 1.7B too (the best open model on the leaderboard).
**VoiceInk has no Qwen3.** What worked for the user is Qwen3 *with hotwords*, so the question
is whether her vocabulary reaches Qwen3 as context. Checked in each project's source
(2026-09-25):

| App | Qwen3 locally | Vocabulary reaches Qwen3? | Maturity |
|---|---|---|---|
| [TypeWhisper](https://github.com/TypeWhisper/typewhisper-mac) (GPL) | Yes, via MLX; 0.6B in 4/5/6/8-bit | Not from its Dictionary: its tests assert dictionary terms are unsupported for Qwen3. The plugin can pass a prompt as context, so another route may exist; **test by hand** | Polished and very active (~1.8k stars, daily releases); push-to-talk/toggle, history, corrections |
| [Qwen Dictation](https://github.com/jhoshim89/qwen-dictation) (MIT) | Yes, 1.7B by default | **Yes**: registered words go to Qwen as recognition context (`~/.qwen-dictation/vocabulary.json`, one term per entry) | "Developer MVP": terminal install, no signed app, one release (v0.1.0); set it up for her |
| `dictate` ported to macOS | Yes (llama.cpp on Metal), hotwords proven | Yes | You maintain it (see "Do it yourself instead") |

Suggested order:
1. Try TypeWhisper and check whether a prompt or context setting carries her terms to Qwen3.
2. If not, install Qwen Dictation for her and convert `voiceink/philosophy-political-theory.json`
   to its one-term-per-entry list.
3. Compare on her voice: Qwen3 with vocabulary vs Parakeet in VoiceInk. `dictate bench` on the
   Linux laptop can run Qwen3 with her terms as hotwords on her recordings.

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
3. Her term list (see "Her own vocabulary").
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
