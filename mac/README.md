# Dictation on your Mac

Press a key, speak, press it again, and what you said is ready to paste. It runs on your
Mac only: nothing you say leaves it.

You need a Mac with an Apple chip (M1 or newer: Apple menu > About This Mac shows "Chip:
Apple M…"; older Intel Macs don't work), macOS 14 or newer, an internet connection for the
first install (about 1 GB), and about 20 minutes.

## Install

1. Unzip the file you were given (double-click it in Finder). Leave the new folder in
   **Downloads**.
2. Open **Terminal**: press Command-Space, type `Terminal`, press Return.
3. Type `bash ` (the word bash and a space), then drag the file `install-mac.sh` from the
   unzipped folder into the Terminal window, so its path appears. Press Return.
4. If macOS asks whether Terminal may access your Downloads folder, click **Allow**.
5. Wait. It downloads the speech model and tests itself. It is done when you see a line
   starting with `Heard:` (it should say "testing dictation, one two three") and two small
   Shortcuts windows open.
6. In each Shortcuts window click **Add Shortcut**. If no windows opened, read the end of the
   Terminal text: it says how to make the two shortcuts by hand.

Then a few clicks, once only:

1. Open the **Shortcuts** app > Settings > Advanced: turn on **Allow Running Scripts**.
2. In Shortcuts, open "Dictate", click the (i) button > **Add Keyboard Shortcut**, and press
   Control-Option-D. Do the same for "Cancel Dictation" with Control-Option-. (the full stop).
3. System Settings > Notifications: allow notifications for the app named in the "Dictation
   is installed" message (probably Script Editor), so you see "Recording…" and "Copied".

## Use

1. Press **Control-Option-D**. The first time, macOS asks for the Microphone: click
   **Allow**, then press it again.
2. Speak. A message says "Recording…".
3. Press **Control-Option-D** again. After a moment a message says "Copied".
4. Click where you want the text and press **Command-V**.

**Control-Option-.** cancels a recording without keeping it.

Everything you dictate is kept in the **Dictations** folder in your home folder: a folder per
day, with the recording and a text file for each one (and a `history.jsonl` file, which you
can ignore).

## Change the keywords and fixes

Your settings are in one text file. You can change:

- `hotwords` (the keywords): a short list of unusual words it keeps getting wrong (names, terms you
  coined). Keep it to the few that really need it; a long list makes it worse.
- `[replacements]`: a fix for something it always gets wrong, written as
  `"what it wrote" = "what you meant"`.
- `history_dir`: where the Dictations folder is. Write the whole path, starting with `~/` or
  `/`, for example `"~/Documents/Dictations"`.

To edit:

1. In Finder, press Shift-Command-G and type `~/.config/dictate`, then press Return.
2. Open `config.toml` with **TextEdit** (right-click > Open With > TextEdit).
3. In TextEdit, if the Format menu offers **Make Plain Text**, choose it. In the Edit >
   Substitutions menu turn **off** Smart Quotes and Smart Dashes. Curly quotes break the file.
4. Change the lines that are already there; don't paste in a second copy. Keep the straight
   quotes `"` and the commas. The file looks like this:

   ```
   hotwords = ["digipolitical"]

   [replacements]
   "coin board" = "coined word"
   ```

   To add a hotword, put it inside the brackets after a comma:
   `hotwords = ["digipolitical", "epistemic apparatus"]`. To add a fix, add a line directly
   under the other `[replacements]` lines, for example `"coin word" = "coined word"`. Don't
   add anything at the very end of the file: it may belong to a different section.
5. Save. The next dictation uses it; nothing to restart. A mistake shows a message "Dictation
   config error" with the line and column; usually a missing quote or comma.

## Change the hotkey

The hotkeys are not in the settings file; they belong to the two shortcuts in the
**Shortcuts** app, so you change them there:

1. Open the **Shortcuts** app and click "Dictate" in the list.
2. Click the (i) button in the toolbar. The current keys (Control-Option-D) are shown in the
   "Keyboard Shortcut" box.
3. Click that box and press the new keys you want, for example Control-Option-R. To remove
   the hotkey, click the small x.
4. Do the same for "Cancel Dictation" if you want to change that one.

Use at least two modifier keys (Control, Option, Command) so it doesn't clash with typing,
and avoid Option-Command-D, which hides the Dock. Nothing else needs changing: the new keys
work straight away. If they don't, check that the shortcut isn't also used by another app
(System Settings > Keyboard > Keyboard Shortcuts).

## Update or remove

- **Update:** unzip the new version and run the install steps again, but type
  ` --no-shortcuts` after the path (so it doesn't create the two shortcuts a second time).
  Your settings and your dictations are kept.
- **Remove:** in Terminal type `bash `, drag `install-mac.sh` in, type ` --uninstall` and
  press Return. Your dictations and settings are kept.

## If something doesn't work

- **Nothing happens when I press the keys:** check the keyboard shortcuts in Shortcuts, and
  that "Allow Running Scripts" is on.
- **No recording starts and no microphone question:** System Settings > Privacy & Security >
  Microphone: allow the app that is listed (Shortcuts, or Terminal).
- **`dictate: command not found` in Terminal:** close that Terminal window and open a new one.
- **The text is wrong on a certain word:** add it to `hotwords` or `[replacements]` as above.
- **Anything else:** keep the Terminal window and send a screenshot of it.

## A more accurate (bigger) model

The installer also has a larger speech model that understands speech better but follows
`hotwords` less, and needs a 2.5 GB download. It is chosen at the first install only, by
typing ` --model 1.7b` after the path in step 3. To switch later, in the settings folder
rename `config.toml` to `config-old.toml`, install again with ` --model 1.7b`, then copy your
`hotwords` and `[replacements]` lines from the old file into the new one.
