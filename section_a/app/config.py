"""Runtime settings from the environment.

Precedence: real environment variables, then `.env` in the project root (it never
overrides a variable that is already set), then bundled defaults for the data paths.
The API key is held here only; it is never logged, traced or put in a prompt.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from services.db import PROJECT_ROOT, db_path, docs_dir


DEFAULT_MAX_TOKENS = 2048
DEFAULT_TIMEOUT_S = 60.0
MAX_TOKENS_RANGE = (256, 16384)


class ConfigError(RuntimeError):
    """A required setting is missing or invalid."""


def parse_max_tokens(raw: str | None) -> int:
    """LLM_MAX_TOKENS: output-token limit per request. Empty or unset means the default."""
    if raw is None or not raw.strip():
        return DEFAULT_MAX_TOKENS
    try:
        value = int(raw.strip())
    except ValueError:
        raise ConfigError(f"LLM_MAX_TOKENS must be a whole number, got {raw.strip()!r}") from None
    low, high = MAX_TOKENS_RANGE
    if not low <= value <= high:
        raise ConfigError(f"LLM_MAX_TOKENS must be between {low} and {high}, got {value}")
    return value


def parse_timeout(raw: str | None) -> float:
    """LLM_TIMEOUT_S: seconds allowed for each model request. Empty or unset means the default."""
    if raw is None or not raw.strip():
        return DEFAULT_TIMEOUT_S
    try:
        value = float(raw.strip())
    except ValueError:
        raise ConfigError(f"LLM_TIMEOUT_S must be a number of seconds, got {raw.strip()!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise ConfigError(f"LLM_TIMEOUT_S must be a positive, finite number of seconds, got {raw.strip()!r}")
    return value


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_model: str
    llm_api_key: str = field(repr=False)  # never printed
    data_db: Path
    docs_dir: Path
    llm_timeout_s: float = DEFAULT_TIMEOUT_S
    llm_max_tokens: int = DEFAULT_MAX_TOKENS
    llm_fallback_model: str | None = None
    tool_timeout_s: float = 30.0
    max_llm_calls: int = 10


def load_settings(env_file: Path | None = None) -> Settings:
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)
    missing = [name for name in ("LLM_BASE_URL", "LLM_MODEL") if not os.environ.get(name, "").strip()]
    if missing:
        raise ConfigError(f"missing settings: {', '.join(missing)} (see .env.example)")
    model = os.environ["LLM_MODEL"].strip()
    fallback = os.environ.get("LLM_FALLBACK_MODEL", "").strip() or None
    if fallback == model:
        raise ConfigError("LLM_FALLBACK_MODEL must differ from LLM_MODEL (leave it empty for no fallback)")
    # Local servers such as Ollama accept any key; an empty one is sent as a placeholder.
    return Settings(
        llm_base_url=os.environ["LLM_BASE_URL"].strip(),
        llm_model=os.environ["LLM_MODEL"].strip(),
        llm_api_key=os.environ.get("LLM_API_KEY", "").strip() or "not-needed",
        data_db=db_path().resolve(),
        docs_dir=docs_dir().resolve(),
        llm_timeout_s=parse_timeout(os.environ.get("LLM_TIMEOUT_S")),
        llm_max_tokens=parse_max_tokens(os.environ.get("LLM_MAX_TOKENS")),
        llm_fallback_model=fallback,
    )
