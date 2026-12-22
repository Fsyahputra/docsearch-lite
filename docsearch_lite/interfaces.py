"""Ports (Protocols) separating use cases from persistence and the LLM."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

from .models import Chunk, Document, IndexSnapshot


class IndexStore(Protocol):
    """SQLite-backed raw snapshot store."""

    def initialize(self) -> None:
        """Create the database file/tables if needed."""
        ...

    def upsert_documents(
        self,
        documents: Sequence[Document],
        chunks: Sequence[Chunk],
        term_counts: Mapping[str, Mapping[str, int]],
    ) -> None:
        """Replace the given documents and all of their chunks atomically."""
        ...

    def load_snapshot(self) -> IndexSnapshot:
        """Load all raw documents, chunks, and term counts for a rebuild."""
        ...

    def get_document(self, document_id: str) -> Document | None:
        """Return one document or ``None``."""
        ...

    def get_chunks(self, document_id: str) -> list[Chunk]:
        """Return chunks for one document ordered by ordinal."""
        ...


class LlmClient(Protocol):
    """Local answering boundary. Must not call cloud or internet services."""

    def complete(self, *, system_prompt: str, user_prompt: str) -> str:
        """Return the model's answer text."""
        ...
