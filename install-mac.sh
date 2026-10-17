#!/bin/bash
# Install dictate on an Apple Silicon Mac: no Homebrew, no sudo, everything under ~/.
# Safe to re-run; it updates in place and keeps an existing config (--model 1.7b adds to it).
#
#   bash install-mac.sh                 install or update
#   bash install-mac.sh --model 1.7b    the larger speech model (2.5 GB) instead of 0.6B (1 GB);
#                                       an existing config gets the model added, its old
#                                       copy kept as config-before-1.7b.toml
#   bash install-mac.sh --no-shortcuts  skip creating the Shortcuts (CI)
#   bash install-mac.sh --uninstall     remove it, keeping history and config
set -euo pipefail

# Pinned downloads, checked against these sha256 sums.
UV_VERSION=0.13.1
UV_SHA256=cfe454573412ff7380d15fc7dae5997ab53ffce72fce0a78e91ddbc84001acd2
# b10734 or later: M5-generation Macs fail to load a model before it. b11612 also has the fix
# for a Metal matmul that goes wrong past 2 GB of weights (the 1.7B model is 2.2 GB).
LLAMA_BUILD=b11612  # libllama 0.6.0, as tested on Linux
LLAMA_SHA256=f54afc174f3b0fd01d520179aaf21caa37e4f11396015f304407a95feb5042ae

REPO_DIR=$(cd -P -- "$(dirname "$0")" >/dev/null && pwd)
BIN=$HOME/.local/bin
SHARE=$HOME/Dictations  # history_dir in mac/config.toml; her history is never touched here
APP=${XDG_DATA_HOME:-$HOME/.local/share}/dictate-app  # uv, llama.cpp, shortcuts: all ours
LLAMA_DIR=$APP/llama.cpp
UV=$APP/uv/uv
# Her own uv settings (if any) must not move or change what we install.
export UV_NO_CONFIG=1 UV_TOOL_BIN_DIR=$BIN
CONFIG=${XDG_CONFIG_HOME:-$HOME/.config}/dictate/config.toml
MODEL=0.6b
WRAPPER_MARK="# written by dictate's install-mac.sh"

step() { printf '\n==> %s\n' "$*"; }
die() { printf '\nerror: %s\n' "$*" >&2; exit 1; }

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

download() {  # url sha256 destination
    curl -fsSL --retry 3 -o "$3" "$1" || die "could not download $1"
    echo "$2  $3" | shasum -a 256 -c - >/dev/null || die "checksum mismatch for $1"
}

check_mac() {
    [ "$(uname -s)" = Darwin ] || die "this installer is for macOS"
    # hw.optional.arm64 is 1 even when this shell runs under Rosetta.
    [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = 1 ] || die "needs an Apple Silicon Mac"
    local major
    major=$(sw_vers -productVersion | cut -d. -f1)
    [ "$major" -ge 14 ] || die "needs macOS 14 or newer (this is $(sw_vers -productVersion))"
}

install_uv() {
    # Our own pinned uv binary, kept apart: a uv she already has is never used or changed. (The tool
    # and Python folders are uv's shared defaults, so a uv she installs later can see them.)
    if [ -x "$UV" ] && [ "$("$UV" --version | cut -d' ' -f2)" = "$UV_VERSION" ]; then
        return
    fi
    step "Installing uv $UV_VERSION"
    download "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-aarch64-apple-darwin.tar.gz" \
        "$UV_SHA256" "$TMP/uv.tar.gz"
    tar xzf "$TMP/uv.tar.gz" -C "$TMP"
    rm -rf "$APP/uv"
    mkdir -p "$APP"
    mv "$TMP/uv-aarch64-apple-darwin" "$APP/uv"
}

install_llama() {
    local dest=$LLAMA_DIR/$LLAMA_BUILD
    if [ ! -x "$dest/llama-server" ]; then
        step "Installing llama.cpp $LLAMA_BUILD (Metal)"
        download "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_BUILD/llama-$LLAMA_BUILD-bin-macos-arm64.tar.gz" \
            "$LLAMA_SHA256" "$TMP/llama.tar.gz"
        tar xzf "$TMP/llama.tar.gz" -C "$TMP"
        # Only the server and the libraries it loads; the other ~25 tools aren't needed.
        local file
        for file in "$TMP/llama-$LLAMA_BUILD"/*; do
            case ${file##*/} in
                llama-server | libllama-server-impl* | libllama.* | libllama-common* | libmtmd* | libggml* | LICENSE) ;;
                *) rm -f "$file" ;;
            esac
        done
        mkdir -p "$LLAMA_DIR"
        rm -rf "$dest"
        mv "$TMP/llama-$LLAMA_BUILD" "$dest"
    fi
    local old
    for old in "$LLAMA_DIR"/*; do
        [ "$old" = "$dest" ] || rm -rf "$old"
    done
    # A wrapper rather than a symlink, so the binary finds the libraries next to it.
    if [ -e "$BIN/llama-server" ] && ! grep -q "$WRAPPER_MARK" "$BIN/llama-server"; then
        die "$BIN/llama-server exists and isn't ours; move it away and re-run"
    fi
    mkdir -p "$BIN"
    printf '#!/bin/sh\n%s\nexec "%s/llama-server" "$@"\n' "$WRAPPER_MARK" "$dest" >"$BIN/llama-server"
    chmod +x "$BIN/llama-server"
}

config_model() {  # what a config says about the en profile: 1.7b, other, none or invalid:<why>
    "${PYTHON:-$("$UV" tool dir)/dictate/bin/python}" -I -c '
import sys, tomllib

try:
    with open(sys.argv[1], "rb") as f:
        profiles = tomllib.load(f).get("profiles", {})
except (OSError, ValueError) as exc:  # unreadable, bad TOML or not UTF-8
    sys.exit(print(f"invalid:{exc}"))
en = profiles.get("en") if isinstance(profiles, dict) else None
chosen = str(en.get("file", "")) if isinstance(en, dict) else ""
print("none" if en is None else "1.7b" if "Qwen3-ASR-1.7B" in chosen else "other")
' "$1"
}

add_model() {
    local new=$TMP/config.toml backup=${CONFIG%.toml}-before-1.7b.toml n=1
    { cat "$CONFIG"; echo; cat "$REPO_DIR/mac/model-1.7b.toml"; } >"$new"
    [ "$(config_model "$new")" = 1.7b ] \
        || die "adding the 1.7B model to $CONFIG did not work, so it is unchanged; add the
[profiles.en] table from $REPO_DIR/mac/model-1.7b.toml to it by hand"
    while [ -e "$backup" ]; do  # an earlier copy is never overwritten
        n=$((n + 1))
        backup=${CONFIG%.toml}-before-1.7b-$n.toml
    done
    cp "$CONFIG" "$backup"
    cp "$new" "$CONFIG"
    echo "Added the 1.7B model to $CONFIG (the old one is kept as $backup)"
}

write_config() {
    if [ ! -f "$CONFIG" ]; then
        mkdir -p "$(dirname "$CONFIG")"
        cp "$REPO_DIR/mac/config.toml" "$CONFIG"
        if [ "$MODEL" = 1.7b ]; then
            cat "$REPO_DIR/mac/model-1.7b.toml" >>"$CONFIG"
        fi
        echo "Config written to $CONFIG"
        return
    fi
    if [ "$MODEL" != 1.7b ]; then
        echo "Keeping your config at $CONFIG"
        return
    fi
    local state
    state=$(config_model "$CONFIG") \
        || die "could not run the Python of the dictate install to read $CONFIG"
    case $state in
        none) add_model ;;
        1.7b) echo "Keeping your config at $CONFIG" ;;
        invalid:*) die "$CONFIG can't be read (${state#invalid:}); fix it and re-run" ;;
        *) die "$CONFIG already has its own [profiles.en]; replace it with the one in
$REPO_DIR/mac/model-1.7b.toml and re-run" ;;
    esac
}

install_dictate() {
    step "Installing dictate"
    # The tested versions from uv.lock, on uv's own Python (never a Homebrew or Xcode one).
    # --reinstall-package: the version number doesn't change between updates.
    "$UV" export --directory "$REPO_DIR" --frozen --no-dev --no-hashes --no-emit-project \
        --quiet -o "$TMP/constraints.txt"
    # With ~/.local/bin on PATH, so uv doesn't warn that it isn't.
    PATH="$BIN:$PATH" "$UV" tool install --force --reinstall-package dictate --managed-python --python 3.14 \
        --compile-bytecode -c "$TMP/constraints.txt" "$REPO_DIR"
    "$UV" tool update-shell >/dev/null 2>&1 || true  # puts ~/.local/bin on PATH for Terminal
    write_config
}

self_test() {
    local size="about 1 GB"
    [ "$MODEL" = 1.7b ] && size="about 2.5 GB"
    step "Self-test (the first run downloads the speech model, $size)"
    say -o "$TMP/test.aiff" "Testing dictation, one two three." || die "say failed"
    afconvert -f WAVE -d LEI16@16000 -c 1 "$TMP/test.aiff" "$TMP/test.wav" \
        || die "afconvert failed"
    local text
    text=$(PATH="$BIN:$PATH" "$BIN/dictate" transcribe "$TMP/test.wav") || die "self-test failed"
    echo "Heard: $text"
    case $(printf '%s' "$text" | tr '[:upper:]' '[:lower:]') in
        *testing*) ;;
        *) die "self-test transcribed the wrong text" ;;
    esac
}

make_shortcut() {  # name, dictate subcommand
    local dir=$APP/shortcuts
    local script="export PATH=\"\$HOME/.local/bin:\$PATH\"; exec dictate $2"
    mkdir -p "$dir"
    cat >"$TMP/$1.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>WFWorkflowActions</key>
  <array>
    <dict>
      <key>WFWorkflowActionIdentifier</key>
      <string>is.workflow.actions.runshellscript</string>
      <key>WFWorkflowActionParameters</key>
      <dict>
        <key>Script</key>
        <string>$script</string>
        <key>Shell</key>
        <string>/bin/zsh</string>
        <key>InputMode</key>
        <string>to stdin</string>
      </dict>
    </dict>
  </array>
  <key>WFWorkflowClientVersion</key>
  <string>2605.0.5</string>
  <key>WFWorkflowMinimumClientVersion</key>
  <integer>900</integer>
  <key>WFWorkflowMinimumClientVersionString</key>
  <string>900</string>
  <key>WFWorkflowIcon</key>
  <dict>
    <key>WFWorkflowIconStartColor</key>
    <integer>4282601983</integer>
    <key>WFWorkflowIconGlyphNumber</key>
    <integer>59511</integer>
  </dict>
  <key>WFWorkflowImportQuestions</key>
  <array/>
  <key>WFWorkflowInputContentItemClasses</key>
  <array/>
  <key>WFWorkflowOutputContentItemClasses</key>
  <array/>
  <key>WFWorkflowTypes</key>
  <array/>
  <key>WFWorkflowHasShortcutInputVariables</key>
  <false/>
</dict>
</plist>
EOF
    # set -e doesn't apply inside an `if` condition, hence the explicit returns.
    plutil -convert binary1 -o "$TMP/$1-unsigned.shortcut" "$TMP/$1.plist" || return 1
    # Kept, not in $TMP: `open` hands the file to Shortcuts, which reads it later.
    shortcuts sign --mode anyone --input "$TMP/$1-unsigned.shortcut" \
        --output "$dir/$1.shortcut" || return 1
    open "$dir/$1.shortcut"
}

install_shortcuts() {
    step "Creating the Shortcuts"
    if make_shortcut "Dictate" toggle && make_shortcut "Cancel Dictation" cancel; then
        echo "Shortcuts opened two import windows: click \"Add Shortcut\" in each."
    else
        echo "Could not create the Shortcuts automatically; make them by hand (see the steps below)."
    fi
}

finish() {
    osascript -e 'display notification "Dictation is installed" with title "dictate"' || true
    cat <<'EOF'

Done. A few clicks are left (once only):

 1. Shortcuts app > Settings > Advanced: turn on "Allow Running Scripts".
 2. If the import windows didn't appear, make two shortcuts by hand, each with one
    "Run Shell Script" action:
      Dictate:           export PATH="$HOME/.local/bin:$PATH"; exec dictate toggle
      Cancel Dictation:  export PATH="$HOME/.local/bin:$PATH"; exec dictate cancel
 3. In Shortcuts, open each one, click (i) > "Add Keyboard Shortcut":
      Dictate: Option-D    Cancel Dictation: Option-Escape
 4. System Settings > Notifications: allow notifications for the app that just showed
    "Dictation is installed" (probably Script Editor), so you see "Recording…" and "Copied".
 5. Press Option-D: macOS asks for the Microphone. Click Allow, then try again.

Use: Option-D, speak, Option-D again, then Command-V to paste.
EOF
    echo "Every dictation is kept in the history_dir set in $CONFIG"
    echo "($SHARE unless you changed it; in Finder: your home folder), one folder"
    echo "per day: the audio and a .txt of the text, named by date and time;"
    echo "run 'dictate history' in Terminal to list the latest."
}

physical() {  # a folder's real path, or nothing if it doesn't exist
    (cd "$1" 2>/dev/null && pwd -P) || true
}

uninstall() {
    # uv missing or failing: remove what it installed ourselves.
    if [ ! -x "$UV" ] || ! "$UV" tool uninstall dictate; then
        local tools=${UV_TOOL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/uv/tools}/dictate
        local target
        target=$(readlink "$BIN/dictate" 2>/dev/null || true)
        # Only a link into our tool folder, however the path is spelled.
        if [ -n "$target" ] && [ -n "$(physical "$tools")" ] \
            && [ "$(physical "$(dirname "$target")/..")" = "$(physical "$tools")" ]; then
            rm -f "$BIN/dictate"
        fi
        rm -rf "$tools"
    fi
    rm -rf "$APP" "$HOME/Library/Caches/dictate"
    if [ -e "$BIN/llama-server" ] && grep -q "$WRAPPER_MARK" "$BIN/llama-server"; then
        rm -f "$BIN/llama-server"
    fi
    echo "Removed dictate. Kept your history (history_dir in your config, $SHARE"
    echo "unless you changed it) and the config itself ($CONFIG)."
    echo "Also left, to delete by hand if nothing else uses them:"
    echo "  the two shortcuts, in the Shortcuts app"
    echo "  the speech model (1 or 2.5 GB): ~/.cache/huggingface/hub/models--ggml-org--Qwen3-ASR-*-GGUF"
    echo "  uv's Python and cache (~/.local/share/uv, ~/.cache/uv)"
    echo "  the line adding ~/.local/bin to PATH in your shell profile (e.g. ~/.zshenv)"
}

main() {
    local shortcuts=1
    while [ $# -gt 0 ]; do
        case $1 in
            --no-shortcuts) shortcuts=0 ;;
            --uninstall) uninstall; return ;;
            --model)
                [ $# -ge 2 ] || die "--model needs 0.6b or 1.7b"
                MODEL=$2
                shift
                ;;
            *) die "unknown option $1" ;;
        esac
        shift
    done
    case $MODEL in 0.6b | 1.7b) ;; *) die "--model must be 0.6b or 1.7b" ;; esac
    check_mac
    install_uv
    install_llama
    install_dictate
    self_test
    # The downloaded Python and package archives; the installed copies stay.
    "$UV" cache clean >/dev/null 2>&1 || true
    if [ "$shortcuts" = 1 ]; then
        install_shortcuts
    fi
    finish
}

[ -n "${INSTALL_MAC_SOURCE_ONLY:-}" ] || main "$@"  # the tests set it to only define the functions
