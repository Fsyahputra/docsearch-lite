"""Application use cases: ingest, search, document lookup, health, ask."""

from __future__ import annotations

import os
import stat
import threading
from dataclasses import dataclass
from pathlib import Path

from .chunking import split_chunks
from .config import Settings
from .errors import (
    DocSearchError,
    DocumentNotFoundError,
    EmptyFileError,
    EmptyQueryError,
    EmptyQuestionError,
    FileDecodeError,
    FileTooLargeError,
    FileUnreadableError,
    IngestPathNotFoundError,
    IngestPathNotReadableError,
    InvalidIngestPathError,
    InvalidKError,
    LlmDisabledError,
    LlmUnavailableError,
)
from .ids import document_id_for_path
from .interfaces import IndexStore, LlmClient
from .models import (
    AskAnswer,
    AskCitation,
    Chunk,
    Document,
    DocumentDetail,
    IngestResult,
    SearchHit,
    Stats,
)
from .tfidf import Tfidf
from .tokenization import count_terms, tokenize

_SUPPORTED_SUFFIXES = frozenset({".txt", ".md", ".markdown"})
_MIN_K = 1
_MAX_K = 50
_NO_HIT_ANSWER = "No relevant documents found."

_ASK_SYSTEM_PROMPT = (
    "You are a document search assistant. Answer the user's question "
    "using only the provided context chunks. Support every claim with the "
    "marker [<chunk_id>] of the chunk it comes from. If the context does "
    "not contain the answer, say so plainly. Never invent chunk ids that "
    "are not present in the context."
)


@dataclass(frozen=True, slots=True)
class _ScanEvent:
    """One candidate path or a filesystem error found while scanning."""

    relative_path: str
    file_path: Path | None = None
    error: DocSearchError | None = None


def _scan_directory(root: Path, *, root_display_path: str) -> list[_ScanEvent]:
    """Collect candidates and filesystem errors in deterministic path order."""
    events: list[_ScanEvent] = []

    def _walk(directory: Path, relative_dir: str) -> None:
        try:
            with os.scandir(directory) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name)
        except OSError:
            detail_path = relative_dir if relative_dir else root_display_path
            events.append(
                _ScanEvent(
                    relative_dir,
                    error=IngestPathNotReadableError(details={"path": detail_path}),
                )
            )
            return
        for entry in entries:
            name = entry.name
            if name.startswith("."):
                continue
            relative = f"{relative_dir}/{name}" if relative_dir else name
            try:
                if entry.is_symlink():
                    continue
                is_directory = entry.is_dir()
                is_file = False if is_directory else entry.is_file()
            except OSError:
                events.append(
                    _ScanEvent(
                        relative,
                        error=FileUnreadableError(details={"path": relative}),
                    )
                )
                continue
            if is_directory:
                _walk(Path(entry.path), relative)
            elif is_file and Path(name).suffix.lower() in _SUPPORTED_SUFFIXES:
                events.append(_ScanEvent(relative, Path(entry.path)))

    _walk(root, "")
    return events


def _load_document(
    file_path: Path, relative_path: str, max_file_bytes: int
) -> Document:
    """Read and validate one candidate file. Size is checked before the content."""
    try:
        stat_result = file_path.stat()
    except OSError:
        raise FileUnreadableError(details={"path": relative_path}) from None
    if stat_result.st_size > max_file_bytes:
        raise FileTooLargeError(
            details={"path": relative_path, "max_bytes": max_file_bytes}
        )
    try:
        raw_bytes = file_path.read_bytes()
    except OSError:
        raise FileUnreadableError(details={"path": relative_path}) from None
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise FileDecodeError(details={"path": relative_path}) from None
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        raise EmptyFileError(details={"path": relative_path})
    return Document(
        document_id=document_id_for_path(file_path),
        file_name=file_path.name,
        source_path=relative_path,
        text=text,
    )


def _validate_tokens(text: str) -> None:
    """Tokenizability shared by search queries and ask questions."""
    if not tokenize(text):
        raise EmptyQueryError()


class SearchService:
    """Orchestrates persistence, chunking, index rebuild, and answering."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: IndexStore,
        index: Tfidf,
        llm: LlmClient | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._index = index
        self._llm = llm
        # Serialises commit-and-rebuild, so an older snapshot cannot be
        # published after a newer one from a concurrent ingest.
        self._ingest_lock = threading.Lock()

    def initialize(self) -> None:
        """Initialize the store and rebuild the in-memory index from raw data."""
        self._store.initialize()
        self._rebuild()

    def _rebuild(self) -> None:
        """Reload the committed snapshot and fit the index to it."""
        snapshot = self._store.load_snapshot()
        self._index.fit(snapshot.chunks, snapshot.term_counts)

    def ingest(self, path: str) -> IngestResult:
        """Read a folder, upsert its documents, commit, then rebuild fully."""
        if not path or not path.strip():
            raise InvalidIngestPathError(details={"path": path})
        root = Path(path)
        try:
            root_stat = root.stat()
        except (FileNotFoundError, NotADirectoryError):
            raise IngestPathNotFoundError(details={"path": path}) from None
        except OSError:
            raise IngestPathNotReadableError(details={"path": path}) from None
        if not stat.S_ISDIR(root_stat.st_mode):
            raise InvalidIngestPathError(details={"path": path})

        events = _scan_directory(root, root_display_path=path)
        events.sort(key=lambda event: event.relative_path)

        documents: list[Document] = []
        for event in events:
            if event.error is not None:
                raise event.error
            if event.file_path is None:
                raise FileUnreadableError(details={"path": event.relative_path})
            documents.append(
                _load_document(
                    event.file_path,
                    event.relative_path,
                    self._settings.max_file_bytes,
                )
            )

        if not documents:
            return IngestResult(documents=0, chunks=0)

        chunks: list[Chunk] = []
        term_counts: dict[str, dict[str, int]] = {}
        for document in documents:
            document_chunks = split_chunks(
                document,
                chunk_size=self._settings.chunk_size,
                chunk_overlap=self._settings.chunk_overlap,
            )
            chunks.extend(document_chunks)
            for chunk in document_chunks:
                term_counts[chunk.chunk_id] = count_terms(chunk.text)

        with self._ingest_lock:
            self._store.upsert_documents(documents, chunks, term_counts)
            self._rebuild()
        return IngestResult(documents=len(documents), chunks=len(chunks))

    def _validate_k(self, k: int) -> None:
        if not _MIN_K <= k <= _MAX_K:
            raise InvalidKError()

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Validate ``query``/``k`` and search the in-memory index."""
        _validate_tokens(query)
        self._validate_k(k)
        return self._index.search(query, k)

    def get_document(self, document_id: str) -> DocumentDetail:
        """Return a document and its chunks, or raise DocumentNotFoundError."""
        document = self._store.get_document(document_id)
        if document is None:
            raise DocumentNotFoundError(details={"document_id": document_id})
        chunks = self._store.get_chunks(document_id)
        return DocumentDetail(document=document, chunks=tuple(chunks))

    def health(self) -> Stats:
        """Return in-memory index size. Health does not probe external services."""
        return self._index.stats

    def ask(self, question: str, k: int = 5) -> AskAnswer:
        """Retrieve context and ask the local LLM, with chunk-id citations."""
        if not tokenize(question):
            raise EmptyQuestionError()
        self._validate_k(k)
        if not self._settings.llm_enabled:
            raise LlmDisabledError()
        if self._llm is None:
            raise LlmUnavailableError()

        hits = self.search(question, k)
        if not hits:
            return AskAnswer(answer=_NO_HIT_ANSWER, citations=())

        citations = tuple(
            AskCitation(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                file_name=hit.file_name,
                snippet=hit.snippet,
            )
            for hit in hits
        )
        context = "\n\n".join(f"[{hit.chunk_id}]\n{hit.snippet}" for hit in hits)
        user_prompt = f"Question: {question}\n\nContext:\n{context}"
        try:
            answer = self._llm.complete(
                system_prompt=_ASK_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
        except Exception as exc:
            raise LlmUnavailableError() from exc
        return AskAnswer(answer=answer, citations=citations)
