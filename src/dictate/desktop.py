import subprocess
import sys


def notify(
    title: str,
    body: str = "",
    urgency: str = "normal",
    timeout_ms: int | None = None,
    tag: str = "dictate",
) -> None:
    """Best-effort notification; never raises, since a keybinding has no terminal.

    Notifications with the same tag replace each other.
    """
    cmd = ["notify-send", "-a", "dictate", "-u", urgency]
    cmd += ["-h", f"string:x-canonical-private-synchronous:{tag}"]
    if timeout_ms is not None:
        cmd += ["-t", str(timeout_ms)]
    try:
        subprocess.run([*cmd, title, body], check=False, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        print(f"{title}: {body}", file=sys.stderr)


def copy_to_clipboard(text: str) -> None:
    subprocess.run(["wl-copy"], input=text, text=True, check=True, timeout=5)
