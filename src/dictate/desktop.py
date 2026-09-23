import subprocess
import sys

SYNC_HINT = "string:x-canonical-private-synchronous:dictate"


def notify(title: str, body: str = "", urgency: str = "normal", timeout_ms: int | None = None):
    """Best-effort notification; never raises, since a keybinding has no terminal."""
    cmd = ["notify-send", "-a", "dictate", "-h", SYNC_HINT, "-u", urgency]
    if timeout_ms is not None:
        cmd += ["-t", str(timeout_ms)]
    try:
        subprocess.run([*cmd, title, body], check=False)
    except OSError:
        print(f"{title}: {body}", file=sys.stderr)


def copy_to_clipboard(text: str) -> None:
    subprocess.run(["wl-copy"], input=text, text=True, check=True)
