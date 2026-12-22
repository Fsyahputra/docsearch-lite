"""Deterministic identifier helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path


def document_id_for_path(path: str | Path) -> str:
    """Return the lowercase SHA-256 hex digest of the resolved path."""
    resolved = Path(path).resolve()
    return hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()


def chunk_id_for(document_id: str, ordinal: int) -> str:
    """Return ``<document_id>:<ordinal>``."""
    return f"{document_id}:{ordinal}"
