"""Minimal in-memory store, used until the index is persisted."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .models import Chunk, Document, IndexSnapshot


class MemoryStore:
    """Keeps documents, chunks, and term counts in dicts. Gone after restart."""

    def __init__(self) -> None:
        self.documents: dict[str, Document] = {}
        self.chunks: dict[str, list[Chunk]] = {}
        self.term_counts: dict[str, dict[str, int]] = {}

    def initialize(self) -> None:
        pass

    def upsert_documents(
        self,
        documents: Sequence[Document],
        chunks: Sequence[Chunk],
        term_counts: Mapping[str, Mapping[str, int]],
    ) -> None:
        for document in documents:
            self.chunks.pop(document.document_id, None)
            self.documents[document.document_id] = document
        for chunk in chunks:
            self.chunks.setdefault(chunk.document_id, []).append(chunk)
        for chunk_id, counts in term_counts.items():
            self.term_counts[chunk_id] = dict(counts)

    def load_snapshot(self) -> IndexSnapshot:
        chunk_list = [chunk for group in self.chunks.values() for chunk in group]
        chunk_list.sort(key=lambda chunk: (chunk.document_id, chunk.ordinal))
        return IndexSnapshot(
            documents=tuple(self.documents.values()),
            chunks=tuple(chunk_list),
            term_counts=dict(self.term_counts),
        )

    def get_document(self, document_id: str) -> Document | None:
        return self.documents.get(document_id)

    def get_chunks(self, document_id: str) -> list[Chunk]:
        return sorted(self.chunks.get(document_id, []), key=lambda chunk: chunk.ordinal)
