import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PROFILES = {
    "en": {"engine": "onnx-asr", "model": "nemo-parakeet-tdt-0.6b-v2", "quantization": "int8"}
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
    profiles: dict[str, dict] = field(default_factory=lambda: dict(DEFAULT_PROFILES))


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

    cfg = Config()
    unknown = set(data) - {"max_seconds", "keep_audio", "history_dir", "profiles"}
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown)}")
    if "max_seconds" in data:
        cfg.max_seconds = float(data["max_seconds"])
    if "keep_audio" in data:
        cfg.keep_audio = bool(data["keep_audio"])
    if "history_dir" in data:
        cfg.history_dir = Path(data["history_dir"]).expanduser()
    for name, profile in data.get("profiles", {}).items():
        if "engine" not in profile and name not in cfg.profiles:
            raise ConfigError(f"{path}: profile {name!r} needs an engine")
        cfg.profiles[name] = {**cfg.profiles.get(name, {}), **profile}
    return cfg
