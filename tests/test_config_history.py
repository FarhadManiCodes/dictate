from datetime import datetime, timedelta
from pathlib import Path

import pytest

from dictate import config, engines, history


def test_missing_config_gives_defaults(tmp_path):
    cfg = config.load(tmp_path / "none.toml")
    assert cfg.max_seconds == 600
    assert cfg.keep_audio is True
    assert cfg.profiles["en"]["engine"] == "llama-cpp"
    assert cfg.profiles["en"]["model"] == "ggml-org/Qwen3-ASR-0.6B-GGUF"
    assert cfg.hotwords == [] and cfg.replacements == {}


def test_config_overrides_and_merges_profiles(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        'max_seconds = 30\nkeep_audio = false\nhistory_dir = "~/h"\n'
        '[profiles.en]\nhotwords = ""\n'
        '[profiles.fa]\nengine = "hf-ctc"\nmodel = "omni"\n'
    )
    cfg = config.load(path)
    assert cfg.max_seconds == 30
    assert cfg.keep_audio is False
    assert not str(cfg.history_dir).startswith("~")
    assert cfg.profiles["en"]["hotwords"] == ""
    assert cfg.profiles["en"]["model"] == config.DEFAULT_PROFILES["en"]["model"]
    assert cfg.profiles["fa"] == {"engine": "hf-ctc", "model": "omni"}


@pytest.mark.parametrize("body", ["max_secs = 3", "[profiles.fa]\nmodel = 'x'", "not toml ["])
def test_bad_config_is_rejected(tmp_path, body):
    path = tmp_path / "config.toml"
    path.write_text(body)
    with pytest.raises(config.ConfigError):
        config.load(path)


def test_history_moves_audio_and_logs(tmp_path):
    wav = tmp_path / "recording-42.wav"
    wav.write_bytes(b"RIFF")
    when = datetime(2026, 9, 23, 15, 4, 5).astimezone()
    entry = history.save(tmp_path / "h", "hello", wav, "en", when)
    day = tmp_path / "h" / "2026-09-23"
    assert not wav.exists()
    assert (day / entry["audio"]).read_bytes() == b"RIFF"
    assert history.recent(tmp_path / "h", 5) == [entry]
    # A pair named by the time, for browsing in the file manager.
    assert entry["audio"] == "2026-09-23 15.04.wav"
    assert (day / "2026-09-23 15.04.txt").read_text() == "hello\n"
    assert (day / "2026-09-23 15.04.txt").stat().st_mode & 0o777 == 0o600


def test_history_pairs_stay_apart_within_one_minute_and_a_failure_says_why(tmp_path):
    when = datetime(2026, 9, 23, 15, 4, 5).astimezone()
    day = tmp_path / "h" / "2026-09-23"
    for text in ("first", ""):
        wav = tmp_path / "recording-42.wav"
        wav.write_bytes(text.encode() or b"RIFF")
        history.save(tmp_path / "h", text, wav, "en", when, error=None if text else "failed")
    assert sorted(p.name for p in day.iterdir()) == [
        "2026-09-23 15.04 (2).txt",
        "2026-09-23 15.04 (2).wav",
        "2026-09-23 15.04.txt",
        "2026-09-23 15.04.wav",
        "history.jsonl",
    ]
    assert (day / "2026-09-23 15.04.wav").read_bytes() == b"first"
    assert (day / "2026-09-23 15.04 (2).txt").read_text() == "(failed: failed)\n"


def test_a_wav_whose_txt_was_deleted_is_not_overwritten(tmp_path):
    when = datetime(2026, 9, 23, 15, 4, 5).astimezone()
    day = tmp_path / "h" / "2026-09-23"
    day.mkdir(parents=True)
    (day / "2026-09-23 15.04.wav").write_bytes(b"old")
    wav = tmp_path / "recording-42.wav"
    wav.write_bytes(b"new")
    entry = history.save(tmp_path / "h", "hello", wav, "en", when)
    assert entry["audio"] == "2026-09-23 15.04 (2).wav"
    assert (day / "2026-09-23 15.04.wav").read_bytes() == b"old"


def test_a_history_entry_that_cannot_be_written_names_the_audio(tmp_path):
    wav = tmp_path / "recording-42.wav"
    wav.write_bytes(b"RIFF")
    when = datetime(2026, 9, 23, 15, 4, 5).astimezone()
    (tmp_path / "h" / "2026-09-23" / "history.jsonl").mkdir(parents=True)  # unwritable
    with pytest.raises(OSError, match="its audio is .*2026-09-23 15.04.wav") as info:
        history.save(tmp_path / "h", "hello", wav, "en", when)
    assert Path(str(info.value).rsplit("its audio is ", 1)[1]).read_bytes() == b"RIFF"


def test_history_without_audio(tmp_path):
    entry = history.save(tmp_path, "text only", None, "en")
    assert "audio" not in entry


def test_recent_spans_days_in_order(tmp_path):
    start = datetime(2026, 9, 20, 9, 0).astimezone()
    for i in range(4):
        history.save(tmp_path, f"t{i}", None, "en", start + timedelta(days=i // 2, minutes=i))
    assert [e["text"] for e in history.recent(tmp_path, 3)] == ["t1", "t2", "t3"]
    assert history.recent(tmp_path, 0) == []


@pytest.mark.parametrize(
    "body",
    [
        'max_seconds = "abc"',
        "max_seconds = true",
        "max_seconds = 0",
        'keep_audio = "false"',
        "history_dir = 5",
        'history_dir = "relative/dir"',
        'profiles = "x"',
        'profiles = { en = "x" }',
        '[profiles.en]\nquantisation = "none"',
        '[profiles.x]\nengine = "nope"\nmodel = "m"',
        "[profiles.en]\nmodel = 3",
    ],
)
def test_config_values_are_validated(tmp_path, body):
    path = tmp_path / "config.toml"
    path.write_text(body)
    with pytest.raises(config.ConfigError):
        config.load(path)


def test_default_profiles_are_not_shared(tmp_path):
    config.load(tmp_path / "none.toml").profiles["en"]["model"] = "changed"
    assert config.load(tmp_path / "none.toml").profiles["en"]["model"] != "changed"


def test_history_is_private(tmp_path):
    wav = tmp_path / "recording-1.wav"
    wav.write_bytes(b"RIFF")
    entry = history.save(tmp_path / "h", "secret", wav, "en")
    day = next((tmp_path / "h").iterdir())
    assert (tmp_path / "h").stat().st_mode & 0o777 == 0o700
    assert day.stat().st_mode & 0o777 == 0o700
    assert (day / entry["audio"]).stat().st_mode & 0o777 == 0o600
    assert (day / "history.jsonl").stat().st_mode & 0o777 == 0o600


def test_recent_skips_corrupt_lines_and_recovers_torn_write(tmp_path):
    when = datetime(2026, 9, 23, 10, 0).astimezone()
    history.save(tmp_path, "first", None, "en", when)
    log = tmp_path / "2026-09-23" / "history.jsonl"
    with open(log, "a") as fh:
        fh.write('[1, 2]\n{"torn": ')
    history.save(tmp_path, "second", None, "en", when)
    assert [e["text"] for e in history.recent(tmp_path, 10)] == ["first", "second"]


def test_history_records_errors(tmp_path):
    entry = history.save(tmp_path, "", None, "en", error="boom")
    assert entry["error"] == "boom"


def test_switching_engine_drops_old_options(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[profiles.en]\nengine = "hf-ctc"\nmodel = "m"\n')
    assert config.load(path).profiles["en"] == {"engine": "hf-ctc", "model": "m"}


def test_recent_survives_torn_multibyte_write(tmp_path):
    when = datetime(2026, 9, 23, 10, 0).astimezone()
    history.save(tmp_path, "café", None, "en", when)
    with open(tmp_path / "2026-09-23" / "history.jsonl", "ab") as fh:
        fh.write('{"time": "x", "text": "né'.encode()[:-1])
    history.save(tmp_path, "après", None, "en", when)
    assert [e["text"] for e in history.recent(tmp_path, 10)] == ["café", "après"]


def test_save_tightens_existing_permissions(tmp_path):
    day = tmp_path / "h" / "2026-09-23"
    day.mkdir(parents=True, mode=0o755)
    (tmp_path / "h").chmod(0o755)
    (day / "history.jsonl").write_text("")
    (day / "history.jsonl").chmod(0o644)
    history.save(tmp_path / "h", "x", None, "en", datetime(2026, 9, 23, 10, 0).astimezone())
    assert (tmp_path / "h").stat().st_mode & 0o777 == 0o755, "user-chosen dir left alone"
    assert day.stat().st_mode & 0o777 == 0o700
    assert (day / "history.jsonl").stat().st_mode & 0o777 == 0o600


def test_transcribe_cpp_profile_needs_file(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[profiles.g]\nengine = "transcribe-cpp"\nmodel = "org/repo"\n')
    with pytest.raises(config.ConfigError, match="file"):
        config.load(path)


def test_every_engine_has_a_module_and_options():
    from dictate import engines

    assert set(engines.ENGINES) == set(engines.ENGINE_MODULES) == set(engines.ENGINE_OPTIONS)


def test_hotwords_and_replacements(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('hotwords = ["papis", " niche "]\n[replacements]\n"Papis ask" = "papis-ask"\n')
    cfg = config.load(path)
    assert cfg.hotwords == ["papis", "niche"]
    assert cfg.replacements == {"Papis ask": "papis-ask"}


@pytest.mark.parametrize("body", ['hotwords = "papis"', "hotwords = [1]", "replacements = [1]"])
def test_bad_hotwords_or_replacements(tmp_path, body):
    path = tmp_path / "config.toml"
    path.write_text(body)
    with pytest.raises(config.ConfigError):
        config.load(path)


def test_hotwords_reach_only_engines_that_take_them(monkeypatch):
    from dictate import cli, engines

    seen = {}
    monkeypatch.setattr(engines, "load", lambda engine, **options: seen.update({engine: options}))
    cfg = config.Config(hotwords=["papis", "niche"])
    cfg.profiles["gpu"] = {"engine": "transcribe-cpp", "model": "m", "file": "f"}
    cli.load_engine(cfg, "en")
    cli.load_engine(cfg, "gpu")
    assert seen["llama-cpp"]["hotwords"] == "papis, niche"
    assert "hotwords" not in seen["transcribe-cpp"]


def test_replacement_keys_are_trimmed_and_duplicates_rejected(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[replacements]\n" papis  ask " = "papis-ask"\n')
    assert config.load(path).replacements == {"papis ask": "papis-ask"}
    path.write_text('[replacements]\n"Foo" = "a"\n"foo" = "b"\n')
    with pytest.raises(config.ConfigError, match="duplicates"):
        config.load(path)


def test_bench_shortlist_names_real_profiles():
    from dictate import cli

    assert set(cli.SHORTLIST) <= set(config.DEFAULT_PROFILES)


def test_missing_llama_server_fails_before_recording(monkeypatch, tmp_path):
    from dictate import cli

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    monkeypatch.setattr(cli, "find_spec", lambda name: True)  # as if the bench group were there
    (tmp_path / "dictate").mkdir()
    (tmp_path / "dictate" / "config.toml").write_text(
        '[profiles.cpu]\nengine = "onnx-asr"\nmodel = "nemo-parakeet-tdt-0.6b-v2"\n'
    )
    with pytest.raises(config.ConfigError, match="llama-server"):
        cli.load_config("en")
    cli.load_config("cpu")


def test_profile_hotwords_are_length_checked_too(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(f'[profiles.en]\nhotwords = "{"x" * 5000}"\n')
    with pytest.raises(config.ConfigError, match="too long"):
        config.load(path)


def test_the_default_model_is_pinned_but_another_model_is_not(tmp_path):
    assert config.load(tmp_path / "none.toml").profiles["en"]["revision"]
    path = tmp_path / "config.toml"
    path.write_text('[profiles.en]\nmodel = "ggml-org/Qwen3-ASR-1.7B-GGUF"\n')
    profile = config.load(path).profiles["en"]
    assert not {"revision", "sha256", "mmproj_sha256"} & set(profile)
    path.write_text('[profiles.en]\nfile = "Qwen3-ASR-0.6B-Q4_K_M.gguf"\n')
    profile = config.load(path).profiles["en"]
    assert "sha256" not in profile
    assert {"revision", "mmproj_sha256"} <= set(profile)


def test_bench_engines_without_their_group_say_how_to_get_it(monkeypatch, tmp_path):
    from dictate import cli

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "find_spec", lambda name: None)
    (tmp_path / "dictate").mkdir()
    (tmp_path / "dictate" / "config.toml").write_text(
        '[profiles.cpu]\nengine = "onnx-asr"\nmodel = "nemo-parakeet-tdt-0.6b-v2"\n'
    )
    with pytest.raises(config.ConfigError, match="--group bench"):
        cli.load_config("cpu")


def test_the_mac_1_7b_snippet_makes_a_pinned_profile(tmp_path):
    mac = Path(__file__).parent.parent / "mac"
    path = tmp_path / "config.toml"
    path.write_text((mac / "config.toml").read_text() + (mac / "model-1.7b.toml").read_text())
    en = config.load(path).profiles["en"]
    assert en["file"] == "Qwen3-ASR-1.7B-Q8_0.gguf"
    assert en["mmproj"] == "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf"
    assert {"revision", "sha256", "mmproj_sha256"} <= set(en)
    assert en["engine"] == "llama-cpp"


def test_llama_cpp_profiles_hold_the_output_to_english_unless_told_otherwise(tmp_path):
    assert config.DEFAULT_PROFILES["en"]["language"] == "English"
    path = tmp_path / "config.toml"
    path.write_text('[profiles.en]\nlanguage = "auto"\n')
    en = config.load(path).profiles["en"]
    assert en["language"] == "auto"
    assert en["file"] == config.DEFAULT_PROFILES["en"]["file"]  # the rest stays pinned
    assert "language" in engines.ENGINE_OPTIONS["llama-cpp"]


def test_a_profiles_language_reaches_the_engine_only_where_it_is_set(monkeypatch):
    from dictate import cli

    seen = {}
    monkeypatch.setattr(engines, "load", lambda engine, **options: seen.update({engine: options}))
    cfg = config.Config()
    cfg.profiles["fa"] = {"engine": "llama-cpp", "model": "m", "file": "f", "mmproj": "p"}
    cfg.profiles["fa2"] = {**cfg.profiles["fa"], "language": "Persian"}
    cli.load_engine(cfg, "en")
    assert seen["llama-cpp"]["language"] == "English"
    cli.load_engine(cfg, "fa")
    assert "language" not in seen["llama-cpp"]  # the engine's own default: auto
    cli.load_engine(cfg, "fa2")
    assert seen["llama-cpp"]["language"] == "Persian"


def test_config_command_reports_the_path_and_load_status(tmp_path, monkeypatch, capsys):
    from dictate import cli

    path = tmp_path / "dictate" / "config.toml"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/llama-server")
    assert cli.main(["config"]) == 0
    out = capsys.readouterr().out
    assert f"config file: {path}" in out and "built-in defaults" in out

    path.parent.mkdir()
    path.write_text('hotwords = ["a"]\n')
    assert cli.main(["config"]) == 0
    assert "loaded ok" in capsys.readouterr().out


def test_config_command_fails_like_the_other_commands(tmp_path, monkeypatch, capsys):
    from dictate import cli

    path = tmp_path / "dictate" / "config.toml"
    path.parent.mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    path.write_text("hotwords = [\u201ca\u201d]\n")  # curly quotes
    assert cli.main(["config"]) == 2
    assert "dictate:" in capsys.readouterr().err

    path.write_text('hotwords = ["a"]\n')
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    assert cli.main(["config"]) == 2
    assert "needs llama-server" in capsys.readouterr().err


@pytest.mark.parametrize("make", ["folder", "not-utf8"])
def test_an_unreadable_config_is_a_config_error_not_a_traceback(tmp_path, monkeypatch, make):
    from dictate import cli

    path = tmp_path / "dictate" / "config.toml"
    path.parent.mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    if make == "folder":
        path.mkdir()
    else:
        path.write_bytes('hotwords = ["Fran\u00e7ois"]\n'.encode("latin-1"))
    with pytest.raises(config.ConfigError, match="can't be read"):
        config.load(path)
    assert cli.main(["history"]) == 2


def test_version_flag_matches_pyproject(capsys, monkeypatch):
    import re

    from dictate import cli

    pyproject = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    expected = re.search(r'^version = "(.+)"', pyproject, re.M).group(1)
    with pytest.raises(SystemExit) as stop:
        cli.main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == f"dictate {expected}"


def test_a_config_is_read_as_utf8_whatever_the_locale(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text('hotwords = ["Fran\u00e7ois"]\n', encoding="utf-8")
    seen = []
    real_read = Path.read_text

    def read_text(self, *args, **kwargs):
        seen.append(kwargs.get("encoding") or (args[0] if args else None))
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    assert config.load(path).hotwords == ["Fran\u00e7ois"]
    assert seen == ["utf-8"]  # an explicit encoding, not whatever the locale says


def test_the_default_profile_is_one_constant():
    from dictate import cli

    assert config.DEFAULT_PROFILE in config.DEFAULT_PROFILES
    parser = cli.build_parser()
    args = parser.parse_args(["transcribe", "x.wav"])
    assert args.profile == config.DEFAULT_PROFILE
