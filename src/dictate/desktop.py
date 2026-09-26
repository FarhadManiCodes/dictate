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


_last_mac_notification: subprocess.Popen | None = None


def _notify_in_background(cmd: list[str]) -> None:
    # osascript is slow to start, so don't wait for it; but let the previous one finish
    # first, or a late "Transcribing…" could land after "Copied".
    global _last_mac_notification
    if _last_mac_notification is not None:
        _last_mac_notification.wait(timeout=2)
    _last_mac_notification = subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL
    )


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
            _notify_in_background(cmd)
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
