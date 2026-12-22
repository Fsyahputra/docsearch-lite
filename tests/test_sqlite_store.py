"""Tests for the SQLite raw-snapshot store."""

from __future__ import annotations

import sqlite3

import pytest

from docsearch_lite.adapters.sqlite import SQLiteIndexStore
from docsearch_lite.models import IndexSnapshot
from tests.support import make_chunk, make_document


def _store(db_path):
    store = SQLiteIndexStore(db_path)
    store.initialize()
    return store


def _initial_data():
    document_a = make_document(
        document_id="doc-a",
        file_name="a.txt",
        source_path="a.txt",
        text="alpha alpha beta",
    )
    document_b = make_document(
        document_id="doc-b",
        file_name="b.txt",
        source_path="b.txt",
        text="gamma",
    )
    chunk_a0 = make_chunk(
        chunk_id="doc-a:0",
        document_id="doc-a",
        file_name="a.txt",
        ordinal=0,
        text="alpha alpha",
        start_char=0,
        end_char=11,
    )
    chunk_a1 = make_chunk(
        chunk_id="doc-a:1",
        document_id="doc-a",
        file_name="a.txt",
        ordinal=1,
        text="beta",
        start_char=12,
        end_char=16,
    )
    chunk_b0 = make_chunk(
        chunk_id="doc-b:0",
        document_id="doc-b",
        file_name="b.txt",
        ordinal=0,
        text="gamma",
        start_char=0,
        end_char=5,
    )
    term_counts = {
        "doc-a:0": {"alpha": 2},
        "doc-a:1": {"beta": 1},
        "doc-b:0": {"gamma": 1},
    }
    return (
        [document_b, document_a],
        [chunk_b0, chunk_a1, chunk_a0],
        term_counts,
    )


def test_initialize_creates_parent_file_and_schema(tmp_path) -> None:
    db_path = tmp_path / "nested" / "deeper" / "store.sqlite3"

    store = SQLiteIndexStore(db_path)
    store.initialize()

    assert db_path.exists()
    conn = sqlite3.connect(db_path)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert {"documents", "chunks", "term_counts"} <= tables

        document_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(documents)")
        }
        assert document_columns == {
            "document_id",
            "file_name",
            "source_path",
            "text",
        }

        chunk_columns = {row[1] for row in conn.execute("PRAGMA table_info(chunks)")}
        assert chunk_columns == {
            "chunk_id",
            "document_id",
            "file_name",
            "ordinal",
            "text",
            "start_char",
            "end_char",
        }

        term_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(term_counts)")
        }
        assert term_columns == {"chunk_id", "term", "count"}

        assert conn.execute("PRAGMA foreign_key_list(chunks)").fetchall()
        assert conn.execute("PRAGMA foreign_key_list(term_counts)").fetchall()
    finally:
        conn.close()


def test_upsert_load_snapshot_lookup_and_ordering(tmp_path) -> None:
    store = _store(tmp_path / "store.sqlite3")
    documents, chunks, term_counts = _initial_data()

    store.upsert_documents(documents, chunks, term_counts)

    snapshot = store.load_snapshot()
    assert [document.document_id for document in snapshot.documents] == [
        "doc-a",
        "doc-b",
    ]
    assert [document.source_path for document in snapshot.documents] == [
        "a.txt",
        "b.txt",
    ]
    assert [chunk.chunk_id for chunk in snapshot.chunks] == [
        "doc-a:0",
        "doc-a:1",
        "doc-b:0",
    ]
    assert snapshot.term_counts == term_counts

    document = store.get_document("doc-a")
    assert document is not None
    assert document.text == "alpha alpha beta"
    assert store.get_document("missing") is None

    assert [chunk.chunk_id for chunk in store.get_chunks("doc-a")] == [
        "doc-a:0",
        "doc-a:1",
    ]
    assert store.get_chunks("missing") == []


def test_empty_database_snapshot(tmp_path) -> None:
    store = _store(tmp_path / "store.sqlite3")

    snapshot = store.load_snapshot()

    assert snapshot == IndexSnapshot(documents=(), chunks=(), term_counts={})


def test_update_replaces_old_chunks_and_term_counts(tmp_path) -> None:
    db_path = tmp_path / "store.sqlite3"
    store = _store(db_path)
    documents, chunks, term_counts = _initial_data()
    store.upsert_documents(documents, chunks, term_counts)

    updated_a = make_document(
        document_id="doc-a",
        file_name="a.txt",
        source_path="a.txt",
        text="replacement",
    )
    replacement_chunk = make_chunk(
        chunk_id="doc-a:0",
        document_id="doc-a",
        file_name="a.txt",
        ordinal=0,
        text="replacement",
        start_char=0,
        end_char=11,
    )
    store.upsert_documents(
        [updated_a],
        [replacement_chunk],
        {"doc-a:0": {"replacement": 1}},
    )

    snapshot = store.load_snapshot()
    assert [document.document_id for document in snapshot.documents] == [
        "doc-a",
        "doc-b",
    ]
    doc_a = next(doc for doc in snapshot.documents if doc.document_id == "doc-a")
    assert doc_a.text == "replacement"
    assert [
        chunk.chunk_id for chunk in snapshot.chunks if chunk.document_id == "doc-a"
    ] == ["doc-a:0"]
    assert snapshot.term_counts["doc-a:0"] == {"replacement": 1}
    assert "doc-a:1" not in snapshot.term_counts
    assert store.get_chunks("doc-a")[0].text == "replacement"

    conn = sqlite3.connect(db_path)
    try:
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE chunk_id = 'doc-a:1'"
            ).fetchone()[0]
            == 0
        )
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM term_counts WHERE chunk_id = 'doc-a:1'"
            ).fetchone()[0]
            == 0
        )
    finally:
        conn.close()


def test_new_store_instance_sees_persisted_snapshot(tmp_path) -> None:
    db_path = tmp_path / "store.sqlite3"
    store = _store(db_path)
    documents, chunks, term_counts = _initial_data()
    store.upsert_documents(documents, chunks, term_counts)
    original = store.load_snapshot()

    reopened = _store(db_path)

    assert reopened.load_snapshot() == original
    assert reopened.get_document("doc-b").text == "gamma"
    assert [chunk.chunk_id for chunk in reopened.get_chunks("doc-a")] == [
        "doc-a:0",
        "doc-a:1",
    ]


def test_invalid_batch_rolls_back_document_and_chunk_changes(tmp_path) -> None:
    store = _store(tmp_path / "store.sqlite3")
    documents, chunks, term_counts = _initial_data()
    store.upsert_documents(documents, chunks, term_counts)
    before = store.load_snapshot()

    updated_a = make_document(
        document_id="doc-a",
        file_name="a.txt",
        source_path="a.txt",
        text="partially updated",
    )
    new_a_chunk = make_chunk(
        chunk_id="doc-a:0",
        document_id="doc-a",
        file_name="a.txt",
        ordinal=0,
        text="partially updated",
        start_char=0,
        end_char=17,
    )
    orphan_chunk = make_chunk(
        chunk_id="missing:0",
        document_id="missing-document",
        file_name="missing.txt",
        text="orphan",
        start_char=0,
        end_char=6,
    )

    with pytest.raises(ValueError):
        store.upsert_documents(
            [updated_a],
            [new_a_chunk, orphan_chunk],
            {"doc-a:0": {"partially": 1}, "missing:0": {"orphan": 1}},
        )

    assert store.load_snapshot() == before
