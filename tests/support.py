"""Shared helpers and test doubles for the canonical DocSearch Lite suite."""

from __future__ import annotations

from pathlib import Path

from docsearch_lite.models import (
    Chunk,
    Document,
    IndexSnapshot,
    Stats,
    SearchHit,
)
from docsearch_lite.ids import chunk_id_for

REPO_ROOT = Path(__file__).resolve().parents[1]
def make_document(
    *,
    document_id: str = "doc-0",
    file_name: str = "doc.txt",
    source_path: str = "doc.txt",
    text: str = "hello world",
) -> Document:
    return Document(
        document_id=document_id,
        file_name=file_name,
        source_path=source_path,
        text=text,
    )


def make_chunk(
    *,
    chunk_id: str | None = None,
    document_id: str = "doc-0",
    file_name: str = "doc.txt",
    ordinal: int = 0,
    text: str = "hello world",
    start_char: int = 0,
    end_char: int | None = None,
) -> Chunk:
    if chunk_id is None:
        chunk_id = chunk_id_for(document_id, ordinal)
    if end_char is None:
        end_char = start_char + len(text)
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        file_name=file_name,
        ordinal=ordinal,
        text=text,
        start_char=start_char,
        end_char=end_char,
    )


def write_text_file(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_bytes_file(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path
