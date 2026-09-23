import copy
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from dictate.engines import ENGINE_OPTIONS, REQUIRED_OPTIONS

PARAKEET_V2 = {"engine": "onnx-asr", "model": "nemo-parakeet-tdt-0.6b-v2", "quantization": "int8"}

# "en" is the default; the rest are the benchmark shortlist (hf-* need the bench group).
DEFAULT_PROFILES = {
    "en": PARAKEET_V2,
    "parakeet-v2": PARAKEET_V2,
    "parakeet-v3": {**PARAKEET_V2, "model": "nemo-parakeet-tdt-0.6b-v3"},
    "granite-ctc": {"engine": "hf-ctc", "model": "ibm-granite/granite-speech-5.0-470m-turboctc"},
    "qwen3-asr": {"engine": "hf-qwen3", "model": "Qwen/Qwen3-ASR-0.6B-hf"},
}


def _xdg(var: str, fallback: str) -> Path:
    return Path(os.environ.get(var) or Path.home() / fallback)


def config_path() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config") / "dictate" / "config.toml"


@dataclass
class Config:
    max_seconds: float = 600
    keep_audio: bool = True
    history_dir: Path = field(
        default_factory=lambda: _xdg("XDG_DATA_HOME", ".local/share") / "dictate"
    )
    profiles: dict[str, dict] = field(default_factory=lambda: copy.deepcopy(DEFAULT_PROFILES))


class ConfigError(ValueError):
    pass


def load(path: Path | None = None) -> Config:
    path = path or config_path()
    try:
        data = tomllib.loads(path.read_text())
    except FileNotFoundError:
        return Config()
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: {exc}") from None
    try:
        return _parse(data)
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from None


def _parse(data: dict) -> Config:
    cfg = Config()
    unknown = set(data) - {"max_seconds", "keep_audio", "history_dir", "profiles"}
    if unknown:
        raise ConfigError(f"unknown keys {sorted(unknown)}")

    if "max_seconds" in data:
        value = data["max_seconds"]
        if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
            raise ConfigError("max_seconds must be a positive number")
        cfg.max_seconds = float(value)
    if "keep_audio" in data:
        if not isinstance(data["keep_audio"], bool):
            raise ConfigError("keep_audio must be true or false")
        cfg.keep_audio = data["keep_audio"]
    if "history_dir" in data:
        if not isinstance(data["history_dir"], str):
            raise ConfigError("history_dir must be a string")
        cfg.history_dir = Path(data["history_dir"]).expanduser()
        if not cfg.history_dir.is_absolute():
            raise ConfigError("history_dir must be an absolute path")

    profiles = data.get("profiles", {})
    if not isinstance(profiles, dict):
        raise ConfigError("profiles must be a table")
    for name, profile in profiles.items():
        if not isinstance(profile, dict):
            raise ConfigError(f"profile {name!r} must be a table")
        base = cfg.profiles.get(name, {})
        # Switching engine starts from scratch: the old engine's options wouldn't apply.
        if "engine" in profile and profile["engine"] != base.get("engine"):
            base = {}
        merged = {**base, **profile}
        _check_profile(name, merged)
        cfg.profiles[name] = merged
    return cfg


def _check_profile(name: str, profile: dict) -> None:
    engine = profile.get("engine")
    if engine not in ENGINE_OPTIONS:
        raise ConfigError(f"profile {name!r}: engine must be one of {sorted(ENGINE_OPTIONS)}")
    unknown = set(profile) - {"engine"} - ENGINE_OPTIONS[engine]
    if unknown:
        raise ConfigError(f"profile {name!r}: unknown keys {sorted(unknown)} for {engine}")
    missing = REQUIRED_OPTIONS.get(engine, set()) - set(profile)
    if missing:
        raise ConfigError(f"profile {name!r}: {engine} needs {sorted(missing)}")
    if not all(isinstance(v, str) for v in profile.values()):
        raise ConfigError(f"profile {name!r}: values must be strings")
