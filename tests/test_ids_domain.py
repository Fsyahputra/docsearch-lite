"""Tests for document and chunk identifiers."""

from __future__ import annotations

import hashlib

from docsearch_lite.ids import chunk_id_for, document_id_for_path


def test_document_id_is_sha256_of_resolved_path(tmp_path) -> None:
    path = tmp_path / "nested" / "document.txt"
    expected = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()

    document_id = document_id_for_path(path)

    assert document_id == expected
    assert len(document_id) == 64
    assert document_id == document_id.lower()
    int(document_id, 16)


def test_document_id_normalizes_relative_segments(tmp_path) -> None:
    path = tmp_path / "folder" / ".." / "document.txt"
    direct = tmp_path / "document.txt"

    assert document_id_for_path(path) == document_id_for_path(direct)
    assert document_id_for_path(str(path)) == document_id_for_path(direct)


def test_document_ids_differ_for_different_paths(tmp_path) -> None:
    assert document_id_for_path(tmp_path / "a.txt") != document_id_for_path(
        tmp_path / "b.txt"
    )


def test_chunk_id_format() -> None:
    assert chunk_id_for("abc123", 0) == "abc123:0"
    assert chunk_id_for("abc123", 7) == "abc123:7"
