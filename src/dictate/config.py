import copy
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from dictate.engines import ENGINE_OPTIONS, REQUIRED_OPTIONS

# The profile the commands use unless told otherwise.
DEFAULT_PROFILE = "en"
# Chosen by benchmark on the user's voice (dictation_app_strategy.md): Qwen3-ASR 0.6B on the
# GPU via llama.cpp, which also takes hotwords. Other engines can be set up as profiles.
DEFAULT_PROFILES = {
    "en": {
        "engine": "llama-cpp",
        "model": "ggml-org/Qwen3-ASR-0.6B-GGUF",
        "file": "Qwen3-ASR-0.6B-Q8_0.gguf",
        "mmproj": "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf",
        # The tested files, byte for byte.
        "revision": "928ab958557df9aa2ef1c93e0e83c7ad0933fae2",
        "sha256": "bca259818b50ca7c4c05e9bdb35a5dc04fa039653a6d6f3f0f331f96f6aa1971",
        "mmproj_sha256": "41a342b5e4c514e968cb756de6cd1b7be39eff43c44c57a2ef5fc6522e36603d",
        # Output is English or nothing; "auto" lets the model switch language.
        "language": "English",
    },
}


PINNED_BY = {
    "model": {"revision", "sha256", "mmproj_sha256"},
    "file": {"sha256"},
    "mmproj": {"mmproj_sha256"},
}
HOTWORDS_MAX_CHARS = 4000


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
    # Recognition context for engines that accept it (llama-cpp), e.g. tool names.
    hotwords: list[str] = field(default_factory=list)
    # Exact fixes applied to every transcript, e.g. {"Papis ask": "papis-ask"}.
    replacements: dict[str, str] = field(default_factory=dict)


class ConfigError(ValueError):
    pass


def load(path: Path | None = None) -> Config:
    path = path or config_path()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Config()
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: {exc}") from None
    except (OSError, UnicodeDecodeError) as exc:  # a folder, unreadable, or not UTF-8
        raise ConfigError(
            f"{path}: can't be read ({getattr(exc, 'strerror', None) or exc})"
        ) from None
    try:
        return _parse(data)
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from None


def _parse(data: dict) -> Config:
    cfg = Config()
    known = {"max_seconds", "keep_audio", "history_dir", "profiles", "hotwords", "replacements"}
    unknown = set(data) - known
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

    if "hotwords" in data:
        words = data["hotwords"]
        if not (isinstance(words, list) and all(isinstance(w, str) for w in words)):
            raise ConfigError("hotwords must be a list of strings")
        cfg.hotwords = [w.strip() for w in words if w.strip()]
        _check_hotwords("hotwords", ", ".join(cfg.hotwords))
    if "replacements" in data:
        table = data["replacements"]
        if not (isinstance(table, dict) and all(isinstance(v, str) for v in table.values())):
            raise ConfigError("replacements must be a table of strings")
        cfg.replacements = {}
        for key, value in table.items():
            phrase = " ".join(key.split())
            if not phrase:
                continue
            if phrase.lower() in {k.lower() for k in cfg.replacements}:
                raise ConfigError(f"replacements: {key!r} duplicates another key")
            cfg.replacements[phrase] = value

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
        # Pins belong to what they pin: another model or file starts unpinned.
        for key, pins in PINNED_BY.items():
            if key in profile and profile[key] != base.get(key):
                base = {k: v for k, v in base.items() if k not in pins}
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
    _check_hotwords(f"profile {name!r}: hotwords", profile.get("hotwords", ""))


def _check_hotwords(label: str, joined: str) -> None:
    # They share the model's 4096-token context with up to 60 s of audio (~800 tokens).
    if len(joined) > HOTWORDS_MAX_CHARS:
        raise ConfigError(f"{label} is too long (keep it under ~300 terms)")
