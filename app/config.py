"""Non-secret TOML configuration and environment secret loading for Jarvis v0.2."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import tomllib
from typing import Any

from dotenv import load_dotenv

DEFAULT_CONFIG_PATH = Path("config.toml")
EXAMPLE_CONFIG_PATH = Path("config.example.toml")

VALID_STT_BACKENDS = {"parakeet", "groq"}
VALID_TTS_BACKENDS = {"piper"}
VALID_LLM_PROVIDERS = {"gemini", "groq", "openai", "openai_compatible"}
VALID_THINKING_LEVELS = {"", "none", "minimal", "low", "medium", "high"}
MIN_GEMINI_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class HotkeyConfig:
    voice: str = "<alt>+b"
    snapshot: str = "<alt>+s"
    cancel: str = "<alt>+x"


@dataclass(frozen=True)
class SttConfig:
    backend: str = "parakeet"
    model: str = "nemo-parakeet-tdt-0.6b-v2"
    quantization: str = "int8"
    model_path: str = ""
    language: str = "en"
    sample_rate: int = 16_000


@dataclass(frozen=True)
class TtsConfig:
    backend: str = "piper"
    voice: str = "en_US-lessac-medium"
    speed: float = 1.0
    threads: int = 4
    model_path: str = ""


@dataclass(frozen=True)
class LlmConfig:
    provider: str = "groq"
    model: str = "qwen/qwen3.8-27b"
    base_url: str = ""
    api_key_env: str = ""
    thinking_level: str = "none"
    timeout_seconds: float = 20.0
    system_prompt_path: Path = Path("prompts/system.md")
    max_steps: int = 6


@dataclass(frozen=True)
class MemoryConfig:
    db_path: Path = Path("memory/conversations.db")
    profile_path: Path = Path("memory/profile.md")
    recent_turns: int = 20


@dataclass(frozen=True)
class JarvisConfig:
    hotkeys: HotkeyConfig = field(default_factory=HotkeyConfig)
    stt: SttConfig = field(default_factory=SttConfig)
    tts: TtsConfig = field(default_factory=TtsConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"Config section [{name}] must be a TOML table.")
    return value


def _validate(cfg: JarvisConfig) -> JarvisConfig:
    if cfg.stt.backend not in VALID_STT_BACKENDS:
        raise ValueError(
            f"Unsupported stt.backend {cfg.stt.backend!r}; expected one of {sorted(VALID_STT_BACKENDS)}."
        )
    if not cfg.stt.model.strip():
        raise ValueError("stt.model must not be empty.")
    if cfg.stt.sample_rate <= 0:
        raise ValueError("stt.sample_rate must be positive.")
    if cfg.tts.backend not in VALID_TTS_BACKENDS:
        raise ValueError(
            f"Unsupported tts.backend {cfg.tts.backend!r}; expected one of {sorted(VALID_TTS_BACKENDS)}."
        )
    if not cfg.tts.voice.strip():
        raise ValueError("tts.voice must not be empty.")
    if not 0.5 <= cfg.tts.speed <= 2.0:
        raise ValueError(f"tts.speed must be between 0.5 and 2.0, got {cfg.tts.speed}.")
    if cfg.tts.threads < 0:
        raise ValueError(f"tts.threads must be non-negative, got {cfg.tts.threads}.")
    if cfg.llm.provider not in VALID_LLM_PROVIDERS:
        raise ValueError(
            f"Unsupported llm.provider {cfg.llm.provider!r}; expected one of {sorted(VALID_LLM_PROVIDERS)}."
        )
    if not cfg.llm.model.strip():
        raise ValueError("llm.model must not be empty.")
    if cfg.llm.provider == "openai_compatible" and not cfg.llm.base_url.strip():
        raise ValueError("llm.base_url is required when llm.provider is 'openai_compatible'.")
    if cfg.llm.thinking_level not in VALID_THINKING_LEVELS:
        raise ValueError(
            f"Unsupported llm.thinking_level {cfg.llm.thinking_level!r}; "
            f"expected one of {sorted(VALID_THINKING_LEVELS)}."
        )
    if cfg.llm.timeout_seconds <= 0:
        raise ValueError(f"llm.timeout_seconds must be positive, got {cfg.llm.timeout_seconds}.")
    if cfg.llm.provider == "gemini" and cfg.llm.timeout_seconds < MIN_GEMINI_TIMEOUT_SECONDS:
        raise ValueError(
            f"llm.timeout_seconds must be at least {MIN_GEMINI_TIMEOUT_SECONDS:.0f}s "
            f"for Gemini API, got {cfg.llm.timeout_seconds}."
        )
    if cfg.llm.max_steps <= 0:
        raise ValueError("llm.max_steps must be positive.")
    if cfg.memory.recent_turns < 0:
        raise ValueError("memory.recent_turns must be non-negative.")
    return cfg


def load_config(config_path: Path | None = None) -> JarvisConfig:
    """Load and validate non-secret settings from TOML.

    If `config_path` is omitted, reads `config.toml` if present, else `config.example.toml`.
    If `config_path` is explicitly passed and missing, raises FileNotFoundError.
    """
    if config_path is not None:
        target = config_path
        if not target.exists():
            raise FileNotFoundError(f"Config file not found: {target}")
    elif DEFAULT_CONFIG_PATH.exists():
        target = DEFAULT_CONFIG_PATH
    elif EXAMPLE_CONFIG_PATH.exists():
        target = EXAMPLE_CONFIG_PATH
    else:
        return _validate(JarvisConfig())

    with target.open("rb") as handle:
        raw = tomllib.load(handle)

    hotkeys_raw = _section(raw, "hotkeys")
    stt_raw = _section(raw, "stt")
    tts_raw = _section(raw, "tts")
    llm_raw = _section(raw, "llm")
    memory_raw = _section(raw, "memory")

    defaults = JarvisConfig()
    cfg = JarvisConfig(
        hotkeys=HotkeyConfig(
            voice=str(hotkeys_raw.get("voice", defaults.hotkeys.voice)),
            snapshot=str(hotkeys_raw.get("snapshot", defaults.hotkeys.snapshot)),
            cancel=str(hotkeys_raw.get("cancel", defaults.hotkeys.cancel)),
        ),
        stt=SttConfig(
            backend=str(stt_raw.get("backend", defaults.stt.backend)),
            model=str(stt_raw.get("model", defaults.stt.model)),
            quantization=str(stt_raw.get("quantization", defaults.stt.quantization)),
            model_path=str(stt_raw.get("model_path", defaults.stt.model_path)),
            language=str(stt_raw.get("language", defaults.stt.language)),
            sample_rate=int(stt_raw.get("sample_rate", defaults.stt.sample_rate)),
        ),
        tts=TtsConfig(
            backend=str(tts_raw.get("backend", defaults.tts.backend)),
            voice=str(tts_raw.get("voice", defaults.tts.voice)),
            speed=float(tts_raw.get("speed", defaults.tts.speed)),
            threads=int(tts_raw.get("threads", defaults.tts.threads)),
            model_path=str(tts_raw.get("model_path", defaults.tts.model_path)),
        ),
        llm=LlmConfig(
            provider=str(llm_raw.get("provider", defaults.llm.provider)).strip().lower(),
            model=str(llm_raw.get("model", defaults.llm.model)),
            base_url=str(llm_raw.get("base_url", defaults.llm.base_url)).strip(),
            api_key_env=str(llm_raw.get("api_key_env", defaults.llm.api_key_env)).strip(),
            thinking_level=str(
                llm_raw.get("thinking_level", defaults.llm.thinking_level)
            ).strip().lower(),
            timeout_seconds=float(
                llm_raw.get("timeout_seconds", defaults.llm.timeout_seconds)
            ),
            system_prompt_path=Path(
                llm_raw.get("system_prompt_path", defaults.llm.system_prompt_path)
            ),
            max_steps=int(llm_raw.get("max_steps", defaults.llm.max_steps)),
        ),
        memory=MemoryConfig(
            db_path=Path(memory_raw.get("db_path", defaults.memory.db_path)),
            profile_path=Path(memory_raw.get("profile_path", defaults.memory.profile_path)),
            recent_turns=int(memory_raw.get("recent_turns", defaults.memory.recent_turns)),
        ),
    )
    return _validate(cfg)


def load_secret(env_var: str, dotenv_path: Path | None = None) -> str:
    """Load a required secret from `.env` or process environment; fail loudly if missing."""
    load_dotenv(dotenv_path=dotenv_path)
    value = os.getenv(env_var, "").strip()
    if not value:
        raise RuntimeError(
            f"Missing required secret {env_var}. Set {env_var} in .env or environment variables."
        )
    return value
