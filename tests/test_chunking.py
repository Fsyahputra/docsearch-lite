"""Tests for deterministic word-window chunking."""

from __future__ import annotations

import itertools

import pytest

from docsearch_lite.chunking import split_chunks
from docsearch_lite.ids import chunk_id_for
from docsearch_lite.models import Document
from tests.support import make_document


def _document(text: str) -> Document:
    return make_document(document_id="doc-1", text=text)


def test_normative_chunking_example() -> None:
    document = _document("alpha beta gamma delta")

    chunks = split_chunks(document, chunk_size=12, chunk_overlap=4)

    assert [(chunk.text, chunk.start_char, chunk.end_char) for chunk in chunks] == [
        ("alpha beta", 0, 10),
        ("beta gamma", 6, 16),
        ("delta", 17, 22),
    ]
    assert [chunk.ordinal for chunk in chunks] == [0, 1, 2]
    assert [chunk.chunk_id for chunk in chunks] == [
        chunk_id_for(document.document_id, 0),
        chunk_id_for(document.document_id, 1),
        chunk_id_for(document.document_id, 2),
    ]
    for chunk in chunks:
        assert chunk.text == document.text[chunk.start_char : chunk.end_char]
        assert chunk.document_id == document.document_id
        assert chunk.file_name == document.file_name


def test_zero_overlap_has_no_repeated_chunks() -> None:
    document = _document("one two three four")

    chunks = split_chunks(document, chunk_size=9, chunk_overlap=0)

    assert [(chunk.text, chunk.start_char, chunk.end_char) for chunk in chunks] == [
        ("one two", 0, 7),
        ("three", 8, 13),
        ("four", 14, 18),
    ]
    for previous, current in itertools.pairwise(chunks):
        assert current.start_char >= previous.end_char


def test_overlap_snaps_to_word_boundary_and_may_be_smaller() -> None:
    document = _document("alpha beta gamma delta")

    chunks = split_chunks(document, chunk_size=12, chunk_overlap=4)

    first, second = chunks[:2]
    actual_overlap = document.text[second.start_char : first.end_char]
    assert actual_overlap == "beta"
    assert len(actual_overlap) <= 4


def test_offsets_ignore_surrounding_whitespace_and_respect_newlines() -> None:
    document = _document("  alpha\n\nbeta   gamma  ")

    chunks = split_chunks(document, chunk_size=10, chunk_overlap=0)

    assert [(chunk.text, chunk.start_char, chunk.end_char) for chunk in chunks] == [
        ("alpha", 2, 7),
        ("beta", 9, 13),
        ("gamma", 16, 21),
    ]
    for chunk in chunks:
        assert chunk.text == document.text[chunk.start_char : chunk.end_char]
        assert not chunk.text.startswith(" ")
        assert not chunk.text.endswith(" ")


def test_long_single_word_is_emitted_alone_with_soft_size_limit() -> None:
    document = _document("supercalifragilisticexpialidocious short")

    chunks = split_chunks(document, chunk_size=6, chunk_overlap=2)

    assert [chunk.text for chunk in chunks] == [
        "supercalifragilisticexpialidocious",
        "short",
    ]
    assert chunks[0].end_char - chunks[0].start_char > 6
    assert chunks[1].text == document.text[chunks[1].start_char : chunks[1].end_char]


@pytest.mark.parametrize("text", ["", "   ", "\n\t\r\n"])
def test_whitespace_only_document_has_no_chunks(text: str) -> None:
    assert split_chunks(_document(text), chunk_size=10, chunk_overlap=2) == []


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (10, -1),
        (10, 10),
    ],
)
def test_invalid_chunk_configuration_raises_value_error(
    chunk_size: int, chunk_overlap: int
) -> None:
    with pytest.raises(ValueError):
        split_chunks(
            _document("alpha beta"),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
