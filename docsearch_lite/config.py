"""Application settings loaded from environment variables."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def _raw(env: Mapping[str, str], name: str, default: str) -> str:
    value = env.get(name)
    return default if value is None else value.strip()


def _parse_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = _raw(env, name, "true" if default else "false").lower()
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be one of: true, false, 1, 0, yes, no, on, off")


def _parse_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = _raw(env, name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _parse_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = _raw(env, name, str(default))
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated runtime configuration."""

    db_path: Path = field(default_factory=lambda: Path("docsearch.db"))
    chunk_size: int = 800
    chunk_overlap: int = 100
    max_file_bytes: int = 1_000_000
    llm_enabled: bool = False
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:0.5b"
    ollama_timeout_seconds: float = 30.0
    host: str = "127.0.0.1"
    port: int = 8000

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate cross-field and range constraints."""
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be greater than zero")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be zero or greater")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.max_file_bytes < 1:
            raise ValueError("max_file_bytes must be greater than zero")
        if not self.ollama_base_url.strip():
            raise ValueError("ollama_base_url must not be empty")
        try:
            ollama_url = urlsplit(self.ollama_base_url)
            ollama_port = ollama_url.port
        except ValueError as exc:
            raise ValueError("ollama_base_url is invalid") from exc
        if (
            ollama_url.scheme != "http"
            or ollama_url.hostname not in {"127.0.0.1", "localhost", "::1"}
            or ollama_url.username is not None
            or ollama_url.password is not None
            or "?" in self.ollama_base_url
            or "#" in self.ollama_base_url
            or ollama_url.netloc.endswith(":")
            or (ollama_port is not None and not 1 <= ollama_port <= 65535)
        ):
            raise ValueError(
                "ollama_base_url must be a local HTTP URL on localhost, "
                "127.0.0.1, or ::1"
            )
        if not self.ollama_model.strip():
            raise ValueError("ollama_model must not be empty")
        if (
            not math.isfinite(self.ollama_timeout_seconds)
            or self.ollama_timeout_seconds <= 0
        ):
            raise ValueError("ollama_timeout_seconds must be greater than zero")
        if not self.host.strip():
            raise ValueError("host must not be empty")
        if not 1 <= self.port <= 65535:
            raise ValueError("port must be between 1 and 65535")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from a mapping (defaults to ``os.environ``)."""
        source = os.environ if env is None else env
        db_path = _raw(source, "DOCSEARCH_DB_PATH", "docsearch.db")
        if not db_path:
            raise ValueError("DOCSEARCH_DB_PATH must not be empty")
        return cls(
            db_path=Path(db_path),
            chunk_size=_parse_int(source, "DOCSEARCH_CHUNK_SIZE", 800),
            chunk_overlap=_parse_int(source, "DOCSEARCH_CHUNK_OVERLAP", 100),
            max_file_bytes=_parse_int(source, "DOCSEARCH_MAX_FILE_BYTES", 1_000_000),
            llm_enabled=_parse_bool(source, "DOCSEARCH_LLM_ENABLED", False),
            ollama_base_url=_raw(
                source, "DOCSEARCH_OLLAMA_BASE_URL", "http://127.0.0.1:11434"
            ),
            ollama_model=_raw(source, "DOCSEARCH_OLLAMA_MODEL", "qwen2.5:0.5b"),
            ollama_timeout_seconds=_parse_float(
                source, "DOCSEARCH_OLLAMA_TIMEOUT_SECONDS", 30.0
            ),
            host=_raw(source, "DOCSEARCH_HOST", "127.0.0.1"),
            port=_parse_int(source, "DOCSEARCH_PORT", 8000),
        )
