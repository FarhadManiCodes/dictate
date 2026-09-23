from datetime import datetime, timedelta

import pytest

from dictate import config, history


def test_missing_config_gives_defaults(tmp_path):
    cfg = config.load(tmp_path / "none.toml")
    assert cfg.max_seconds == 600
    assert cfg.keep_audio is True
    assert cfg.profiles["en"]["model"] == "nemo-parakeet-tdt-0.6b-v2"


def test_config_overrides_and_merges_profiles(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        'max_seconds = 30\nkeep_audio = false\nhistory_dir = "~/h"\n'
        '[profiles.en]\nquantization = "none"\n'
        '[profiles.fa]\nengine = "sherpa-onnx"\nmodel = "omni"\n'
    )
    cfg = config.load(path)
    assert cfg.max_seconds == 30
    assert cfg.keep_audio is False
    assert not str(cfg.history_dir).startswith("~")
    assert cfg.profiles["en"] == {
        "engine": "onnx-asr",
        "model": "nemo-parakeet-tdt-0.6b-v2",
        "quantization": "none",
    }
    assert cfg.profiles["fa"] == {"engine": "sherpa-onnx", "model": "omni"}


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


def test_history_without_audio(tmp_path):
    entry = history.save(tmp_path, "text only", None, "en")
    assert "audio" not in entry


def test_recent_spans_days_in_order(tmp_path):
    start = datetime(2026, 9, 20, 9, 0).astimezone()
    for i in range(4):
        history.save(tmp_path, f"t{i}", None, "en", start + timedelta(days=i // 2, minutes=i))
    assert [e["text"] for e in history.recent(tmp_path, 3)] == ["t1", "t2", "t3"]
    assert history.recent(tmp_path, 0) == []
