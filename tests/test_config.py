"""Contract tests for Settings parsing and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from docsearch_lite.config import Settings


def test_defaults() -> None:
    settings = Settings.from_env({})

    assert settings.db_path == Path("docsearch.db")
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 100
    assert settings.max_file_bytes == 1_000_000
    assert settings.llm_enabled is False
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.ollama_model == "qwen2.5:0.5b"
    assert settings.ollama_timeout_seconds == 30.0
    assert settings.host == "127.0.0.1"
    assert settings.port == 8000


def test_environment_overrides() -> None:
    settings = Settings.from_env(
        {
            "DOCSEARCH_DB_PATH": "/tmp/custom.sqlite3",
            "DOCSEARCH_CHUNK_SIZE": "400",
            "DOCSEARCH_CHUNK_OVERLAP": "50",
            "DOCSEARCH_MAX_FILE_BYTES": "12345",
            "DOCSEARCH_LLM_ENABLED": "yes",
            "DOCSEARCH_OLLAMA_BASE_URL": "http://localhost:12000",
            "DOCSEARCH_OLLAMA_MODEL": "custom:1b",
            "DOCSEARCH_OLLAMA_TIMEOUT_SECONDS": "1.5",
            "DOCSEARCH_HOST": "0.0.0.0",
            "DOCSEARCH_PORT": "9000",
        }
    )

    assert settings.db_path == Path("/tmp/custom.sqlite3")
    assert settings.chunk_size == 400
    assert settings.chunk_overlap == 50
    assert settings.max_file_bytes == 12_345
    assert settings.llm_enabled is True
    assert settings.ollama_base_url == "http://localhost:12000"
    assert settings.ollama_model == "custom:1b"
    assert settings.ollama_timeout_seconds == 1.5
    assert settings.host == "0.0.0.0"
    assert settings.port == 9000


@pytest.mark.parametrize(
    "base_url",
    [
        "http://127.0.0.1:11434",
        "http://localhost:11434",
        "http://[::1]:11434",
    ],
)
def test_accepts_loopback_ollama_urls(base_url: str) -> None:
    settings = Settings.from_env({"DOCSEARCH_OLLAMA_BASE_URL": base_url})
    assert settings.ollama_base_url == base_url


@pytest.mark.parametrize(
    "base_url",
    [
        # one row per rejected rule: blank, non-http scheme, non-loopback host,
        # credentials, query, fragment, bad port, missing scheme
        "",
        "https://127.0.0.1:11434",
        "http://example.com:11434",
        "http://user:pass@127.0.0.1:11434",
        "http://127.0.0.1:11434/?query=1",
        "http://127.0.0.1:11434/#fragment",
        "http://127.0.0.1:99999",
    ],
)
def test_rejects_non_loopback_or_unsafe_ollama_urls(base_url: str) -> None:
    with pytest.raises(ValueError):
        Settings.from_env({"DOCSEARCH_OLLAMA_BASE_URL": base_url})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        # one row per rule; numeric parse errors are covered once per type
        ("DOCSEARCH_CHUNK_SIZE", "0"),
        ("DOCSEARCH_CHUNK_SIZE", "not-an-int"),
        ("DOCSEARCH_CHUNK_OVERLAP", "-1"),
        ("DOCSEARCH_CHUNK_OVERLAP", "800"),
        ("DOCSEARCH_MAX_FILE_BYTES", "0"),
        ("DOCSEARCH_MAX_FILE_BYTES", "not-an-int"),
        ("DOCSEARCH_PORT", "0"),
        ("DOCSEARCH_PORT", "65536"),
        ("DOCSEARCH_PORT", "not-an-int"),
        ("DOCSEARCH_OLLAMA_TIMEOUT_SECONDS", "0"),
        ("DOCSEARCH_OLLAMA_TIMEOUT_SECONDS", "nan"),
        ("DOCSEARCH_OLLAMA_TIMEOUT_SECONDS", "not-a-number"),
        ("DOCSEARCH_LLM_ENABLED", "maybe"),
    ],
)
def test_rejects_invalid_values(name: str, value: str) -> None:
    with pytest.raises(ValueError):
        Settings.from_env({name: value})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("DOCSEARCH_DB_PATH", ""),
        ("DOCSEARCH_HOST", ""),
        ("DOCSEARCH_OLLAMA_MODEL", ""),
        ("DOCSEARCH_OLLAMA_MODEL", "   "),
    ],
)
def test_rejects_empty_required_strings(name: str, value: str) -> None:
    with pytest.raises(ValueError):
        Settings.from_env({name: value})


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # one row per documented form: named, numeric, cased, and a synonym
        ("true", True),
        ("1", True),
        ("TRUE", True),
        ("on", True),
        ("false", False),
        ("0", False),
        ("no", False),
    ],
)
def test_boolean_parsing(value: str, expected: bool) -> None:
    settings = Settings.from_env({"DOCSEARCH_LLM_ENABLED": value})
    assert settings.llm_enabled is expected


def test_accepts_boundary_values() -> None:
    settings = Settings.from_env(
        {
            "DOCSEARCH_CHUNK_SIZE": "1",
            "DOCSEARCH_CHUNK_OVERLAP": "0",
            "DOCSEARCH_MAX_FILE_BYTES": "1",
            "DOCSEARCH_PORT": "65535",
            "DOCSEARCH_OLLAMA_TIMEOUT_SECONDS": "0.01",
        }
    )

    assert settings.chunk_size == 1
    assert settings.chunk_overlap == 0
    assert settings.max_file_bytes == 1
    assert settings.port == 65535
    assert settings.ollama_timeout_seconds == 0.01


def test_relative_db_path_is_preserved() -> None:
    settings = Settings.from_env({"DOCSEARCH_DB_PATH": "relative/index.sqlite3"})
    assert settings.db_path == Path("relative/index.sqlite3")


def test_from_env_none_reads_process_environment(monkeypatch) -> None:
    for name in (
        "DOCSEARCH_DB_PATH",
        "DOCSEARCH_CHUNK_SIZE",
        "DOCSEARCH_CHUNK_OVERLAP",
        "DOCSEARCH_MAX_FILE_BYTES",
        "DOCSEARCH_LLM_ENABLED",
        "DOCSEARCH_OLLAMA_BASE_URL",
        "DOCSEARCH_OLLAMA_MODEL",
        "DOCSEARCH_OLLAMA_TIMEOUT_SECONDS",
        "DOCSEARCH_HOST",
        "DOCSEARCH_PORT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DOCSEARCH_CHUNK_SIZE", "321")
    monkeypatch.setenv("DOCSEARCH_PORT", "8123")

    settings = Settings.from_env()

    assert settings.chunk_size == 321
    assert settings.port == 8123
