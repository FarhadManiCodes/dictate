import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dictate import config as cfg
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


INSTALLER = Path(__file__).parent.parent / "install-mac.sh"
RC6_CONFIG = (
    'hotwords = ["digipolitical", "Foucault"]\n\n[replacements]\n"coin board" = "coined word"'
)
BIG = "Qwen3-ASR-1.7B-Q8_0.gguf"


def installer_step(step, config, model):
    """Run one function of install-mac.sh against `config`, as the installer does."""
    setup = 'INSTALL_MAC_SOURCE_ONLY=1; source "$1"; CONFIG=$2; REPO_DIR=$3; MODEL=$4; PYTHON=$5'
    script = f"{setup}; {step}"
    args = ["/bin/bash", "-c", script, "_", str(INSTALLER), str(config), str(INSTALLER.parent)]
    return subprocess.run([*args, model, sys.executable], capture_output=True, text=True)


def test_the_installer_adds_1_7b_to_an_existing_config_and_keeps_a_copy(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(RC6_CONFIG)  # no trailing newline, as a hand edit may leave it
    for _ in range(2):  # the second run changes nothing
        assert installer_step("write_config", config, "1.7b").returncode == 0
    loaded = cfg.load(config)
    assert loaded.hotwords == ["digipolitical", "Foucault"]
    assert loaded.replacements == {"coin board": "coined word"}
    assert loaded.profiles["en"]["file"] == BIG
    assert config.read_text().splitlines().count("[profiles.en]") == 1
    assert (tmp_path / "config-before-1.7b.toml").read_text() == RC6_CONFIG


def test_the_installer_leaves_a_config_alone_without_the_1_7b_option(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(RC6_CONFIG)
    run = installer_step("write_config", config, "0.6b")
    assert run.returncode == 0
    assert "Keeping your config" in run.stdout
    assert config.read_text() == RC6_CONFIG
    assert list(tmp_path.iterdir()) == [config]


def test_a_new_config_with_1_7b_needs_no_copy(tmp_path):
    config = tmp_path / "dictate" / "config.toml"
    assert installer_step("write_config", config, "1.7b").returncode == 0
    assert cfg.load(config).profiles["en"]["file"] == BIG
    assert list(config.parent.iterdir()) == [config]


def with_profile(profile):
    """A config with `profile` added: tables go last, top-level keys before the first table."""
    if profile.lstrip().startswith("["):
        return f"{RC6_CONFIG}\n\n{profile}"
    return f"{profile}{RC6_CONFIG}"


OTHER_MODEL = [
    '[profiles.en]\nfile = "other.gguf"\n',
    '  [profiles.en]\nfile = "other.gguf"\n',
    '[ profiles.en ]\nfile = "other.gguf"\n',
    '[profiles."en"]\nfile = "other.gguf"\n',
    "[profiles.'en']\nfile = 'other.gguf'\n",
    'profiles.en.file = "other.gguf"\n',
    'profiles = { en = { file = "other.gguf" } }\n',
    '[profiles]\nen = { file = "other.gguf" }\n',
]


@pytest.mark.parametrize("profile", OTHER_MODEL)
def test_any_spelling_of_another_en_profile_stops_the_installer(tmp_path, profile):
    config = tmp_path / "config.toml"
    text = with_profile(profile)
    config.write_text(text)
    run = installer_step("write_config", config, "1.7b")
    assert run.returncode == 1
    assert "already has its own [profiles.en]" in run.stderr
    assert config.read_text() == text
    assert list(tmp_path.iterdir()) == [config]


def big(quote='"', key="file"):
    return f"[profiles.en]\n{key} = {quote}{BIG}{quote}\n"


HAS_1_7B = [
    big(),
    big("'"),
    big('"""'),
    big("'''"),
    big(key='"file"'),
    f'profiles.en.file = "{BIG}"\n',
    f'profiles = {{ en = {{ file = "{BIG}" }} }}\n',
    f'[profiles.en]\nmodel = "ggml-org/Qwen3-ASR-1.7B-GGUF"\nfile = "{BIG}"\n',
]


@pytest.mark.parametrize("profile", HAS_1_7B)
def test_any_spelling_of_the_1_7b_profile_is_recognized(tmp_path, profile):
    config = tmp_path / "config.toml"
    text = with_profile(profile)
    config.write_text(text)
    run = installer_step("write_config", config, "1.7b")
    assert run.returncode == 0
    assert "Keeping your config" in run.stdout
    assert config.read_text() == text
    assert list(tmp_path.iterdir()) == [config]


@pytest.mark.parametrize(
    "profiles",
    [
        '[profiles.cpu]\nengine = "onnx-asr"\nmodel = "m"\n',
        '[profiles]\ncpu = { engine = "onnx-asr", model = "m" }\n',
        f'[profiles.big]\nengine = "llama-cpp"\nfile = "{BIG}"\nmodel = "m"\nmmproj = "p"\n',
    ],
)
def test_other_profiles_do_not_stop_the_installer(tmp_path, profiles):
    config = tmp_path / "config.toml"
    config.write_text(f"{RC6_CONFIG}\n\n{profiles}")
    assert installer_step("write_config", config, "1.7b").returncode == 0
    assert cfg.load(config).profiles["en"]["file"] == BIG


def test_a_comment_naming_the_1_7b_model_does_not_count_as_having_it(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(f"# tried Qwen3-ASR-1.7B\n{RC6_CONFIG}")
    assert installer_step("write_config", config, "1.7b").returncode == 0
    assert cfg.load(config).profiles["en"]["file"] == BIG


def test_an_unreadable_config_is_reported_and_left_alone(tmp_path):
    config = tmp_path / "config.toml"
    text = "hotwords = [\u201cdigipolitical\u201d]\n"  # TextEdit's curly quotes
    config.write_text(text)
    run = installer_step("write_config", config, "1.7b")
    assert run.returncode == 1
    assert "can't be read" in run.stderr
    assert config.read_text() == text
    assert list(tmp_path.iterdir()) == [config]


def test_each_copy_is_kept_and_never_overwritten(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(RC6_CONFIG)
    installer_step("write_config", config, "1.7b")
    later = RC6_CONFIG + '\n"coin word" = "coined word"'  # table removed, a fix added
    config.write_text(later)
    run = installer_step("write_config", config, "1.7b")
    assert "config-before-1.7b-2.toml" in run.stdout
    assert (tmp_path / "config-before-1.7b.toml").read_text() == RC6_CONFIG
    assert (tmp_path / "config-before-1.7b-2.toml").read_text() == later


@pytest.mark.parametrize("encoding", ["latin-1", "utf-16"])
def test_a_config_saved_in_another_encoding_is_reported_and_left_alone(tmp_path, encoding):
    config = tmp_path / "config.toml"
    config.write_bytes('hotwords = ["Fran\u00e7ois"]\n'.encode(encoding))
    before = config.read_bytes()
    run = installer_step("write_config", config, "1.7b")
    assert run.returncode == 1
    assert "can't be read" in run.stderr
    assert "Traceback" not in run.stderr
    assert config.read_bytes() == before


def test_a_profiles_table_the_model_cannot_be_added_to_says_what_to_do(tmp_path):
    config = tmp_path / "config.toml"
    text = f'profiles = {{ cpu = {{ engine = "onnx-asr", model = "m" }} }}\n{RC6_CONFIG}\n'
    config.write_text(text)
    run = installer_step("write_config", config, "1.7b")
    assert run.returncode == 1
    assert "by hand" in run.stderr
    assert config.read_text() == text
    assert list(tmp_path.iterdir()) == [config]


def test_the_model_file_decides_which_model_a_profile_uses(tmp_path):
    config = tmp_path / "config.toml"
    profile = (
        '[profiles.en]\nfile = "Qwen3-ASR-0.6B-Q8_0.gguf"\nmodel = "ggml-org/Qwen3-ASR-1.7B-GGUF"\n'
    )
    text = f"{RC6_CONFIG}\n\n{profile}"
    config.write_text(text)
    run = installer_step("write_config", config, "1.7b")
    assert run.returncode == 1
    assert "already has its own [profiles.en]" in run.stderr


def test_a_missing_python_is_not_blamed_on_the_config(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(RC6_CONFIG)
    script = (
        'INSTALL_MAC_SOURCE_ONLY=1; source "$1"; CONFIG=$2; MODEL=1.7b; PYTHON=$3; write_config'
    )
    args = [
        "/bin/bash",
        "-c",
        script,
        "_",
        str(INSTALLER),
        str(config),
        str(tmp_path / "no-python"),
    ]
    run = subprocess.run(args, capture_output=True, text=True)
    assert run.returncode == 1
    assert "could not run the Python" in run.stderr
    assert "profiles.en" not in run.stderr
    assert config.read_text() == RC6_CONFIG


def test_the_installer_runs_when_bash_reads_it_from_stdin():
    run = subprocess.run(
        ["/bin/bash", "-s", "--", "--model", "x"],
        input=INSTALLER.read_text(), capture_output=True, text=True,
    )  # fmt: skip
    assert run.returncode == 1
    assert "--model must be" in run.stderr


def run_uninstall(home, *, uv=None, link="own", tool_dir=None, make_tools=True):
    """Run the installer's uninstall() against a throwaway home folder.

    `uv` is None (no private uv) or the exit status of a stub uv that removes nothing.
    `link` is what ~/.local/bin/dictate is: a link into the tool folder ("own"), the same
    link spelled differently ("dotted"), a link elsewhere ("foreign"), a plain file ("file")
    or nothing ("none").
    """
    (home / ".local/share/dictate-app/uv").mkdir(parents=True)
    (home / "Library/Caches/dictate").mkdir(parents=True)
    tools = tool_dir or home / ".local/share/uv/tools/dictate"
    if make_tools:
        (tools / "bin").mkdir(parents=True)
        (tools / "bin/dictate").write_text("x")
    bin_dir = home / ".local/bin"
    bin_dir.mkdir(parents=True)
    other = home / "elsewhere"
    other.write_text("x")
    mine = tools / "bin/dictate"
    kinds = {"own": mine, "dotted": f"{tools}/./bin/dictate", "foreign": other}
    if link in kinds:
        (bin_dir / "dictate").symlink_to(kinds[link])
    elif link == "file":
        (bin_dir / "dictate").write_text("my own script")
    log = home / "uv.log"
    if uv is not None:
        stub = home / ".local/share/dictate-app/uv/uv"
        stub.write_text(f'#!/bin/sh\necho "$*" >> {log}\nexit {uv}\n')
        stub.chmod(0o755)
    env = {**os.environ, "HOME": str(home), "INSTALL_MAC_SOURCE_ONLY": "1"}
    env.pop("XDG_DATA_HOME", None)
    env.pop("UV_TOOL_DIR", None)
    if tool_dir:
        env["UV_TOOL_DIR"] = str(tool_dir.parent)
    run = subprocess.run(
        ["/bin/bash", "-c", 'source "$1"; uninstall', "_", str(INSTALLER)],
        capture_output=True, text=True, env=env,
    )  # fmt: skip
    return run, tools, bin_dir / "dictate", log


def test_uninstall_asks_uv_to_remove_the_tool_and_does_nothing_by_hand(tmp_path):
    run, tools, link, log = run_uninstall(tmp_path, uv=0)
    assert run.returncode == 0
    assert log.read_text().strip() == "tool uninstall dictate"
    assert tools.exists() and link.is_symlink()  # the stub uv removed nothing; neither did we
    assert not (tmp_path / ".local/share/dictate-app").exists()
    assert not (tmp_path / "Library/Caches/dictate").exists()


@pytest.mark.parametrize("uv", [None, 1])  # no private uv, or one that fails
def test_uninstall_removes_the_tool_and_its_link_when_uv_cannot(tmp_path, uv):
    run, tools, link, _ = run_uninstall(tmp_path, uv=uv)
    assert run.returncode == 0
    assert not tools.exists()
    assert not link.is_symlink()
    assert not (tmp_path / ".local/share/dictate-app").exists()
    assert not (tmp_path / "Library/Caches/dictate").exists()


def test_uninstall_recognises_its_link_however_the_path_is_spelled(tmp_path):
    _, tools, link, _ = run_uninstall(tmp_path, link="dotted")
    assert not tools.exists()
    assert not link.is_symlink()


@pytest.mark.parametrize("link", ["file", "foreign"])
def test_uninstall_keeps_a_dictate_that_is_not_ours(tmp_path, link):
    _, tools, bin_dictate, _ = run_uninstall(tmp_path, link=link)
    assert not tools.exists()
    assert bin_dictate.exists() or bin_dictate.is_symlink()


def test_uninstall_without_uv_follows_uv_tool_dir(tmp_path):
    custom = tmp_path / "mytools" / "dictate"
    _, tools, link, _ = run_uninstall(tmp_path, tool_dir=custom)
    assert tools == custom
    assert not custom.exists()
    assert not link.is_symlink()


@pytest.mark.parametrize("make_tools", [True, False])
def test_uninstall_copes_with_a_missing_link_and_a_missing_tool_folder(tmp_path, make_tools):
    run, tools, _, _ = run_uninstall(tmp_path, link="none", make_tools=make_tools)
    assert run.returncode == 0
    assert not tools.exists()
    assert not (tmp_path / ".local/share/dictate-app").exists()
