"""Shared helpers and test doubles for the canonical DocSearch Lite suite."""

from __future__ import annotations

import builtins
import io
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from docsearch_lite.config import Settings
from docsearch_lite.errors import DocSearchError
from docsearch_lite.ids import chunk_id_for
from docsearch_lite.models import (
    Chunk,
    Document,
    IndexSnapshot,
    SearchHit,
    Stats,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA = REPO_ROOT / "sample_data"
MANIFEST_PATH = REPO_ROOT / "tests" / "fixtures" / "manifest.json"
MANIFEST: list[dict[str, str]] = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))[
    "documents"
]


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


def make_search_hit(chunk: Chunk, *, score: float = 0.5) -> SearchHit:
    return SearchHit(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        file_name=chunk.file_name,
        snippet=chunk.text,
        score=score,
        start_char=chunk.start_char,
        end_char=chunk.end_char,
    )


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "db_path": tmp_path / "docsearch.sqlite3",
        "chunk_size": 800,
        "chunk_overlap": 100,
        "max_file_bytes": 1_000_000,
        "llm_enabled": False,
        "ollama_base_url": "http://127.0.0.1:11434",
        "ollama_model": "qwen2.5:0.5b",
        "ollama_timeout_seconds": 30.0,
        "host": "127.0.0.1",
        "port": 8000,
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def write_text_file(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_bytes_file(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def assert_error(response, status_code: int, code: str) -> dict:
    """Assert the stable API error envelope and return ``error``."""
    assert response.status_code == status_code, response.text
    body = response.json()
    assert set(body) == {"error"}, body
    error = body["error"]
    assert set(error) == {"code", "message", "details"}, error
    assert error["code"] == code, error
    assert isinstance(error["message"], str) and error["message"], error
    assert isinstance(error["details"], dict), error
    return error


def assert_docsearch_error(exc: DocSearchError, code: str, status_code: int) -> None:
    assert isinstance(exc, DocSearchError)
    assert exc.code == code, exc
    assert exc.status_code == status_code, exc
    assert isinstance(exc.details, dict)


class FakeStore:
    """In-memory IndexStore used by service tests."""

    def __init__(self, snapshot: IndexSnapshot | None = None) -> None:
        self._documents: dict[str, Document] = {}
        self._chunks: dict[str, list[Chunk]] = {}
        self._term_counts: dict[str, dict[str, int]] = {}
        self.calls: list[str] = []
        self.initialize_calls = 0
        self.load_calls = 0
        self.upsert_calls: list[
            tuple[tuple[Document, ...], tuple[Chunk, ...], dict[str, dict[str, int]]]
        ] = []
        self.get_document_calls = 0
        self.get_chunks_calls = 0
        if snapshot is not None:
            self._replace(snapshot.documents, snapshot.chunks, snapshot.term_counts)

    def _replace(
        self,
        documents: Sequence[Document],
        chunks: Sequence[Chunk],
        term_counts: Mapping[str, Mapping[str, int]],
    ) -> None:
        for document in documents:
            for old_chunk in self._chunks.get(document.document_id, []):
                self._term_counts.pop(old_chunk.chunk_id, None)
            self._documents[document.document_id] = document
            self._chunks[document.document_id] = []
        for chunk in chunks:
            self._chunks.setdefault(chunk.document_id, []).append(chunk)
        for chunk_id, counts in term_counts.items():
            self._term_counts[chunk_id] = dict(counts)

    def _snapshot(self) -> IndexSnapshot:
        documents = tuple(
            sorted(
                self._documents.values(),
                key=lambda document: (document.source_path, document.document_id),
            )
        )
        chunks = tuple(
            chunk
            for document_id in sorted(self._chunks)
            for chunk in sorted(
                self._chunks[document_id], key=lambda chunk: chunk.ordinal
            )
        )
        return IndexSnapshot(
            documents=documents,
            chunks=chunks,
            term_counts={
                chunk_id: dict(counts) for chunk_id, counts in self._term_counts.items()
            },
        )

    @property
    def snapshot(self) -> IndexSnapshot:
        """Current snapshot without recording a store call."""
        return self._snapshot()

    def initialize(self) -> None:
        self.initialize_calls += 1
        self.calls.append("initialize")

    def upsert_documents(
        self,
        documents: Sequence[Document],
        chunks: Sequence[Chunk],
        term_counts: Mapping[str, Mapping[str, int]],
    ) -> None:
        self.calls.append("upsert")
        self.upsert_calls.append(
            (
                tuple(documents),
                tuple(chunks),
                {k: dict(v) for k, v in term_counts.items()},
            )
        )
        self._replace(documents, chunks, term_counts)

    def load_snapshot(self) -> IndexSnapshot:
        self.load_calls += 1
        self.calls.append("load")
        return self._snapshot()

    def get_document(self, document_id: str) -> Document | None:
        self.get_document_calls += 1
        self.calls.append("get_document")
        return self._documents.get(document_id)

    def get_chunks(self, document_id: str) -> list[Chunk]:
        self.get_chunks_calls += 1
        self.calls.append("get_chunks")
        return sorted(
            self._chunks.get(document_id, []), key=lambda chunk: chunk.ordinal
        )


class SpyStore:
    """Delegating wrapper that records store calls."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.calls: list[str] = []

    def initialize(self) -> None:
        self.calls.append("initialize")
        self.inner.initialize()

    def upsert_documents(self, documents, chunks, term_counts) -> None:
        self.calls.append("upsert")
        self.inner.upsert_documents(documents, chunks, term_counts)

    def load_snapshot(self) -> IndexSnapshot:
        self.calls.append("load")
        return self.inner.load_snapshot()

    def get_document(self, document_id: str) -> Document | None:
        self.calls.append("get_document")
        return self.inner.get_document(document_id)

    def get_chunks(self, document_id: str) -> list[Chunk]:
        self.calls.append("get_chunks")
        return self.inner.get_chunks(document_id)


class FakeIndex:
    """Index double recording fit/search calls."""

    def __init__(self, hits: Sequence[SearchHit] | None = None) -> None:
        self.hits = list(hits or [])
        self.fit_calls: list[
            tuple[tuple[Chunk, ...], Mapping[str, Mapping[str, int]] | None]
        ] = []
        self.search_calls: list[tuple[str, int]] = []
        self.stats = Stats(documents=0, chunks=0, terms=0)

    def fit(
        self,
        chunks: Sequence[Chunk],
        term_counts: Mapping[str, Mapping[str, int]] | None = None,
    ) -> None:
        self.fit_calls.append((tuple(chunks), term_counts))
        terms: set[str] = set()
        if term_counts is not None:
            for counts in term_counts.values():
                terms.update(counts)
        self.stats = Stats(
            documents=len({chunk.document_id for chunk in chunks}),
            chunks=len(chunks),
            terms=len(terms),
        )

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        self.search_calls.append((query, k))
        if k <= 0:
            return []
        return list(self.hits[:k])


class FakeLlm:
    """LlmClient double recording prompts."""

    def __init__(self, answer: str = "Jawaban berdasarkan konteks.") -> None:
        self.answer = answer
        self.calls: list[tuple[str, str]] = []
        self.error: Exception | None = None

    def complete(self, *, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if self.error is not None:
            raise self.error
        return self.answer


def deny_path_read(monkeypatch, target: Path) -> None:
    """Make a single file look unreadable without relying on chmod/root."""
    resolved_target = Path(target).resolve()
    real_path_open = Path.open

    def guarded_path_open(self, *args, **kwargs):
        if Path(self).resolve() == resolved_target:
            raise PermissionError(f"denied: {self}")
        return real_path_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_path_open)

    real_builtin_open = builtins.open

    def guarded_builtin_open(file, *args, **kwargs):
        try:
            candidate = Path(file).resolve()
        except TypeError:
            candidate = None
        if candidate == resolved_target:
            raise PermissionError(f"denied: {file}")
        return real_builtin_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_builtin_open)

    real_io_open = io.open

    def guarded_io_open(file, *args, **kwargs):
        try:
            candidate = Path(file).resolve()
        except TypeError:
            candidate = None
        if candidate == resolved_target:
            raise PermissionError(f"denied: {file}")
        return real_io_open(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", guarded_io_open)


def deny_directory_listing(monkeypatch, target: Path) -> None:
    """Make a directory look unreadable without relying on chmod/root."""
    resolved_target = Path(target).resolve()
    real_scandir = os.scandir
    real_listdir = os.listdir
    real_iterdir = Path.iterdir
    real_glob = Path.glob
    real_rglob = Path.rglob

    def guarded_scandir(path="."):
        if Path(path).resolve() == resolved_target:
            raise PermissionError(f"denied: {path}")
        return real_scandir(path)

    def guarded_listdir(path="."):
        if Path(path).resolve() == resolved_target:
            raise PermissionError(f"denied: {path}")
        return real_listdir(path)

    def guarded_iterdir(self):
        if Path(self).resolve() == resolved_target:
            raise PermissionError(f"denied: {self}")
        return real_iterdir(self)

    def guarded_glob(self, pattern, *args, **kwargs):
        if Path(self).resolve() == resolved_target:
            raise PermissionError(f"denied: {self}")
        return real_glob(self, pattern, *args, **kwargs)

    def guarded_rglob(self, pattern, *args, **kwargs):
        if Path(self).resolve() == resolved_target:
            raise PermissionError(f"denied: {self}")
        return real_rglob(self, pattern, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", guarded_scandir)
    monkeypatch.setattr(os, "listdir", guarded_listdir)
    monkeypatch.setattr(Path, "iterdir", guarded_iterdir)
    monkeypatch.setattr(Path, "glob", guarded_glob)
    monkeypatch.setattr(Path, "rglob", guarded_rglob)
