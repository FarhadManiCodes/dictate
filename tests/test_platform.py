import subprocess
import sys

import pytest

from dictate import desktop, session


@pytest.fixture
def runs(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    return calls


def test_mac_notification_passes_text_as_arguments(monkeypatch, runs):
    monkeypatch.setattr(sys, "platform", "darwin")
    desktop.notify('Say "hi"', "body", urgency="critical", timeout_ms=0, tag="t")
    cmd = runs[0][0]
    assert cmd[0] == "osascript"
    assert cmd[-2:] == ['Say "hi"', "body"]


def test_linux_notification_is_unchanged(monkeypatch, runs):
    monkeypatch.setattr(sys, "platform", "linux")
    desktop.notify("T", "b", timeout_ms=10, tag="t")
    assert runs[0][0] == [
        "notify-send", "-a", "dictate", "-u", "normal",
        "-h", "string:x-canonical-private-synchronous:t", "-t", "10", "T", "b",
    ]  # fmt: skip


def test_notify_never_raises(monkeypatch):
    def broken(*a, **k):
        raise OSError("no osascript")

    monkeypatch.setattr(desktop.subprocess, "run", broken)
    desktop.notify("T")


def test_mac_clipboard_forces_utf8(monkeypatch, runs):
    monkeypatch.setattr(sys, "platform", "darwin")
    desktop.copy_to_clipboard("naïve…")
    cmd, kwargs = runs[0]
    assert cmd == ["pbcopy"]
    assert kwargs["input"] == "naïve…"
    assert kwargs["env"]["LANG"] == "en_US.UTF-8"


def test_runtime_dir_without_xdg_is_per_user(monkeypatch, tmp_path):
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(session.tempfile, "gettempdir", lambda: str(tmp_path))
    path = session.runtime_dir()
    assert path == tmp_path / f"dictate-{session.os.getuid()}"
    assert path.stat().st_mode & 0o777 == 0o700
