import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dictate import desktop, session


@pytest.fixture
def runs(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(desktop.subprocess, "run", fake_run)
    monkeypatch.setattr(desktop.subprocess, "Popen", fake_run)
    monkeypatch.setattr(desktop, "_last_mac_notification", None)
    return calls


def test_mac_notification_passes_text_as_arguments(monkeypatch, runs):
    monkeypatch.setattr(sys, "platform", "darwin")
    desktop.notify('Say "hi"', "body", urgency="critical", timeout_ms=0, tag="t")
    cmd = runs[0][0]
    assert cmd[0] == "osascript"
    assert cmd[-2:] == ['Say "hi"', "body"]


def test_mac_notifications_keep_their_order(monkeypatch):
    events = []

    class Osascript:
        def __init__(self, cmd, **kwargs):
            self.title = cmd[-2]
            events.append(f"start {self.title}")

        def wait(self, timeout):
            events.append(f"wait {self.title}")

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(desktop.subprocess, "Popen", Osascript)
    monkeypatch.setattr(desktop, "_last_mac_notification", None)
    desktop.notify("Transcribing…")
    desktop.notify("Copied")
    assert events == ["start Transcribing…", "wait Transcribing…", "start Copied"]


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
    assert kwargs["env"]["LC_ALL"] == "en_US.UTF-8"
    assert kwargs["encoding"] == "utf-8"


def test_runtime_dir_uses_xdg(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert session.runtime_dir() == tmp_path / "dictate"


def test_runtime_dir_on_mac_ignores_tmpdir(monkeypatch, tmp_path):
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    account = SimpleNamespace(pw_dir=str(tmp_path))
    monkeypatch.setattr(session.pwd, "getpwuid", lambda uid: account)
    assert session.runtime_dir() == tmp_path / "Library/Caches/dictate"


def test_runtime_dir_owned_by_someone_else_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    real_uid = session.os.getuid()
    monkeypatch.setattr(session.os, "getuid", lambda: real_uid + 1)
    with pytest.raises(session.ConfigError, match="another user"):
        session.runtime_dir()


def test_runtime_dir_without_xdg_is_per_user(monkeypatch, tmp_path):
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(session.tempfile, "gettempdir", lambda: str(tmp_path))
    path = session.runtime_dir()
    assert path == tmp_path / f"dictate-{session.os.getuid()}"
    assert path.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("args", [["--model"], ["--model", "2b"], ["--bogus"]])
def test_the_mac_installer_rejects_bad_options(args):
    script = Path(__file__).parent.parent / "install-mac.sh"
    run = subprocess.run(["/bin/bash", str(script), *args], capture_output=True, text=True)
    assert run.returncode == 1
    assert "error:" in run.stderr
