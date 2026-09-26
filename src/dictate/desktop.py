import os
import subprocess
import sys

# AppleScript receives title and body as arguments, so no text is ever parsed as script.
MAC_NOTIFY = [
    "osascript",
    "-e", "on run argv",
    "-e", "display notification (item 2 of argv) with title (item 1 of argv)",
    "-e", "end run",
]  # fmt: skip


def _notify_command(title: str, body: str, urgency: str, timeout_ms: int | None, tag: str):
    if sys.platform == "darwin":  # no urgency, timeout or replacement there
        return [*MAC_NOTIFY, title, body]
    cmd = ["notify-send", "-a", "dictate", "-u", urgency]
    cmd += ["-h", f"string:x-canonical-private-synchronous:{tag}"]
    if timeout_ms is not None:
        cmd += ["-t", str(timeout_ms)]
    return [*cmd, title, body]


def notify(
    title: str,
    body: str = "",
    urgency: str = "normal",
    timeout_ms: int | None = None,
    tag: str = "dictate",
) -> None:
    """Best-effort notification; never raises, since a keybinding has no terminal.

    Notifications with the same tag replace each other (Linux only).
    """
    try:
        cmd = _notify_command(title, body, urgency, timeout_ms, tag)
        if sys.platform == "darwin":
            # osascript is slow to start and can't replace notifications anyway: don't wait.
            subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        else:
            subprocess.run(cmd, check=False, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        print(f"{title}: {body}", file=sys.stderr)


def copy_to_clipboard(text: str) -> None:
    if sys.platform == "darwin":
        # pbcopy decodes stdin by the locale, which is unset when launched from Shortcuts.
        env = {**os.environ, "LC_ALL": "en_US.UTF-8"}
        subprocess.run(["pbcopy"], input=text, encoding="utf-8", check=True, timeout=5, env=env)
    else:
        subprocess.run(["wl-copy"], input=text, text=True, check=True, timeout=5)
