# Dictation on your Mac

Press a key, speak, press it again: the text is on your clipboard. Runs only on your Mac.
Needs an Apple-chip Mac (M1 or newer), macOS 14 or newer, and internet.

## 1. Install

Unzip the file into **Downloads**. Open **Terminal** (Command-Space, type `Terminal`). Paste
this line and press Return:

```bash
bash ~/Downloads/dictate-0.1.2/install-mac.sh --model 1.7b
```

When Terminal prints `Done.`, two Shortcuts windows are open: click **Add Shortcut** in each.

*`--model 0.6b` installs the smaller model (1 GB instead of 2.5 GB). The model is chosen at the first install; to change it later see section 6.*

## 2. Set up (once)

1. **Shortcuts** app > Settings > Advanced: turn on **Allow Running Scripts**.
2. Select **Dictate**, click (i) > **Add Keyboard Shortcut**, press Control-Option-D.
   For **Cancel Dictation**, press Control-Option-. (full stop).
3. System Settings > Notifications: allow the app named in the "Dictation is installed" message.

## 3. Use

Control-Option-D, speak, Control-Option-D, then Command-V to paste. Control-Option-. cancels.
The first time, allow the Microphone when macOS asks. Every dictation is saved in the
**Dictations** folder in your home folder.

## 4. Keywords and fixes

```bash
open -e ~/.config/dictate/config.toml
```

In TextEdit turn off Edit > Substitutions > Smart Quotes and Smart Dashes. `hotwords` are words
it gets wrong (keep the list short). Each fix under `[replacements]` is `"what it wrote" =
"what you meant"`; add new ones right under the last fix:

```toml
hotwords = ["digipolitical", "epistemic apparatus"]

[replacements]
"coin board" = "coined word"
"coin word" = "coined word"
```

Save with Command-S. The next dictation uses it.

## 5. Change the hotkey

**Shortcuts** > select **Dictate** > (i) > click the key box > press the new keys.

## 6. Update, switch model, remove

Keep the unzipped folder. Your settings and dictations are always kept.

Update (use the new version's folder name; it keeps your model):

```bash
bash ~/Downloads/dictate-0.1.2/install-mac.sh --no-shortcuts
```

Switch model (then copy your keywords and fixes from `config-old.toml` into the new
`config.toml`):

```bash
mv ~/.config/dictate/config.toml ~/.config/dictate/config-old.toml
bash ~/Downloads/dictate-0.1.2/install-mac.sh --no-shortcuts --model 0.6b
```

Remove (the two shortcuts and the model download stay; the installer lists them):

```bash
bash ~/Downloads/dictate-0.1.2/install-mac.sh --uninstall
```

## Problems

- **Keys do nothing:** check the two shortcuts and Allow Running Scripts.
- **No microphone question:** System Settings > Privacy & Security > Microphone: allow
  Shortcuts or Terminal.
- **`dictate: command not found`:** close Terminal and open it again.
- **`No such file or directory`:** the folder isn't in Downloads. Type `bash ` and drag
  `install-mac.sh` into the Terminal window, add ` --model 1.7b`, press Return.
