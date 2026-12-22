"""SQLite implementation of :class:`docsearch_lite.interfaces.IndexStore`."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path

from ..models import Chunk, Document, IndexSnapshot

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS documents (
        document_id TEXT PRIMARY KEY,
        file_name   TEXT NOT NULL,
        source_path TEXT NOT NULL,
        text        TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chunks (
        chunk_id     TEXT PRIMARY KEY,
        document_id  TEXT NOT NULL
                     REFERENCES documents(document_id) ON DELETE CASCADE,
        file_name    TEXT NOT NULL,
        ordinal      INTEGER NOT NULL,
        text         TEXT NOT NULL,
        start_char   INTEGER NOT NULL,
        end_char     INTEGER NOT NULL,
        UNIQUE (document_id, ordinal)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS term_counts (
        chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
        term     TEXT NOT NULL,
        count    INTEGER NOT NULL CHECK (count > 0),
        PRIMARY KEY (chunk_id, term)
    )
    """,
)


class SQLiteIndexStore:
    """Raw snapshot store backed by the stdlib ``sqlite3`` module."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        """Open a connection with foreign keys enabled."""
        connection = sqlite3.connect(self._db_path)
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        """Create parent directory, database, and tables if missing."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            for statement in _SCHEMA_STATEMENTS:
                connection.execute(statement)
            connection.commit()

    def upsert_documents(
        self,
        documents: Sequence[Document],
        chunks: Sequence[Chunk],
        term_counts: Mapping[str, Mapping[str, int]],
    ) -> None:
        """Replace documents/chunks/term counts in one transaction."""
        chunks_by_document: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            chunks_by_document.setdefault(chunk.document_id, []).append(chunk)

        document_ids = {document.document_id for document in documents}
        for chunk in chunks:
            if chunk.document_id not in document_ids:
                raise ValueError(
                    f"chunk {chunk.chunk_id!r} references document"
                    f" {chunk.document_id!r} that is not part of the batch"
                )
        known_chunk_ids = {chunk.chunk_id for chunk in chunks}
        for chunk_id in term_counts:
            if chunk_id not in known_chunk_ids:
                raise ValueError(
                    f"term_counts references chunk {chunk_id!r}"
                    " that is not part of the batch"
                )

        with closing(self._connect()) as connection:
            try:
                for document in documents:
                    connection.execute(
                        "DELETE FROM documents WHERE document_id = ?",
                        (document.document_id,),
                    )
                    connection.execute(
                        (
                            "INSERT INTO documents"
                            " (document_id, file_name, source_path, text)"
                            " VALUES (?, ?, ?, ?)"
                        ),
                        (
                            document.document_id,
                            document.file_name,
                            document.source_path,
                            document.text,
                        ),
                    )
                    for chunk in chunks_by_document.get(document.document_id, ()):
                        connection.execute(
                            (
                                "INSERT INTO chunks"
                                " (chunk_id, document_id, file_name, ordinal,"
                                " text, start_char, end_char)"
                                " VALUES (?, ?, ?, ?, ?, ?, ?)"
                            ),
                            (
                                chunk.chunk_id,
                                chunk.document_id,
                                chunk.file_name,
                                chunk.ordinal,
                                chunk.text,
                                chunk.start_char,
                                chunk.end_char,
                            ),
                        )
                        for term, count in sorted(
                            term_counts.get(chunk.chunk_id, {}).items()
                        ):
                            connection.execute(
                                (
                                    "INSERT INTO term_counts"
                                    " (chunk_id, term, count)"
                                    " VALUES (?, ?, ?)"
                                ),
                                (chunk.chunk_id, term, count),
                            )
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def load_snapshot(self) -> IndexSnapshot:
        """Load the full raw snapshot for an index rebuild."""
        with closing(self._connect()) as connection:
            documents = tuple(
                Document(
                    document_id=row[0],
                    file_name=row[1],
                    source_path=row[2],
                    text=row[3],
                )
                for row in connection.execute(
                    (
                        "SELECT document_id, file_name, source_path, text"
                        " FROM documents"
                        " ORDER BY source_path, document_id"
                    )
                )
            )
            chunks = tuple(
                Chunk(
                    chunk_id=row[0],
                    document_id=row[1],
                    file_name=row[2],
                    ordinal=row[3],
                    text=row[4],
                    start_char=row[5],
                    end_char=row[6],
                )
                for row in connection.execute(
                    (
                        "SELECT chunk_id, document_id, file_name, ordinal,"
                        " text, start_char, end_char"
                        " FROM chunks"
                        " ORDER BY document_id, ordinal"
                    )
                )
            )
            term_counts: dict[str, dict[str, int]] = {}
            for chunk_id, term, count in connection.execute(
                "SELECT chunk_id, term, count FROM term_counts"
            ):
                term_counts.setdefault(chunk_id, {})[term] = count
        return IndexSnapshot(
            documents=documents,
            chunks=chunks,
            term_counts=term_counts,
        )

    def get_document(self, document_id: str) -> Document | None:
        """Return one document or ``None``."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                (
                    "SELECT document_id, file_name, source_path, text"
                    " FROM documents WHERE document_id = ?"
                ),
                (document_id,),
            ).fetchone()
        if row is None:
            return None
        return Document(
            document_id=row[0],
            file_name=row[1],
            source_path=row[2],
            text=row[3],
        )

    def get_chunks(self, document_id: str) -> list[Chunk]:
        """Return document chunks ordered by ordinal."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                (
                    "SELECT chunk_id, document_id, file_name, ordinal,"
                    " text, start_char, end_char"
                    " FROM chunks WHERE document_id = ? ORDER BY ordinal"
                ),
                (document_id,),
            ).fetchall()
        return [
            Chunk(
                chunk_id=row[0],
                document_id=row[1],
                file_name=row[2],
                ordinal=row[3],
                text=row[4],
                start_char=row[5],
                end_char=row[6],
            )
            for row in rows
        ]
