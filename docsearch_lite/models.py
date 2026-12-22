"""Domain dataclasses shared by the core, persistence, and API layers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Document:
    """A source file normalized into memory and persisted as raw text."""

    document_id: str
    file_name: str
    source_path: str
    text: str


@dataclass(frozen=True, slots=True)
class Chunk:
    """One indexed region of a document."""

    chunk_id: str
    document_id: str
    file_name: str
    ordinal: int
    text: str
    start_char: int
    end_char: int


@dataclass(frozen=True, slots=True)
class DocumentDetail:
    """A document plus its chunks in ordinal order."""

    document: Document
    chunks: tuple[Chunk, ...]


@dataclass(frozen=True, slots=True)
class IndexSnapshot:
    """Everything needed to rebuild the in-memory index from SQLite."""

    documents: tuple[Document, ...] = ()
    chunks: tuple[Chunk, ...] = ()
    term_counts: Mapping[str, Mapping[str, int]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class IngestResult:
    """Counts produced by one ingest request."""

    documents: int
    chunks: int


@dataclass(frozen=True, slots=True)
class Stats:
    """In-memory index size."""

    documents: int
    chunks: int
    terms: int


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One ranked chunk. ``snippet`` is the full chunk text."""

    chunk_id: str
    document_id: str
    file_name: str
    snippet: str
    score: float
    start_char: int
    end_char: int


@dataclass(frozen=True, slots=True)
class AskCitation:
    """A chunk used as context for an answer."""

    chunk_id: str
    document_id: str
    file_name: str
    snippet: str


@dataclass(frozen=True, slots=True)
class AskAnswer:
    """Answer text plus the chunks it is allowed to cite."""

    answer: str
    citations: tuple[AskCitation, ...]
