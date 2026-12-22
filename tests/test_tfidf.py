"""Contract tests for the manual TF-IDF index."""

from __future__ import annotations

import math
from collections import Counter

import pytest

from docsearch_lite.models import Stats
from docsearch_lite.tfidf import Tfidf

from tests.support import make_chunk


def _corpus_chunks():
    return [
        make_chunk(
            chunk_id="doc-a:0",
            document_id="doc-a",
            file_name="a.txt",
            text="apple apple banana",
            start_char=0,
            end_char=18,
        ),
        make_chunk(
            chunk_id="doc-b:0",
            document_id="doc-b",
            file_name="b.txt",
            text="banana cherry",
            start_char=0,
            end_char=13,
        ),
        make_chunk(
            chunk_id="doc-c:0",
            document_id="doc-c",
            file_name="c.txt",
            text="cherry",
            start_char=0,
            end_char=6,
        ),
    ]


def _term_counts():
    return {
        "doc-a:0": {"apple": 2, "banana": 1},
        "doc-b:0": {"banana": 1, "cherry": 1},
        "doc-c:0": {"cherry": 1},
    }


def _idf(term: str, document_frequencies: Counter[str], n_chunks: int) -> float:
    return math.log((n_chunks + 1) / (document_frequencies[term] + 1)) + 1


def _cosine(
    query_terms: list[str],
    chunk_counts: dict[str, int],
    document_frequencies: Counter[str],
    n_chunks: int,
) -> float:
    query_counts = Counter(query_terms)
    query_weights: dict[str, float] = {}
    for term, count in query_counts.items():
        if document_frequencies[term] == 0:
            continue
        query_weights[term] = (1 + math.log(count)) * _idf(
            term, document_frequencies, n_chunks
        )
    chunk_weights = {
        term: (1 + math.log(count))
        * _idf(term, document_frequencies, n_chunks)
        for term, count in chunk_counts.items()
        if document_frequencies[term] > 0
    }
    query_norm = math.sqrt(sum(weight * weight for weight in query_weights.values()))
    chunk_norm = math.sqrt(sum(weight * weight for weight in chunk_weights.values()))
    if query_norm == 0 or chunk_norm == 0:
        return 0.0
    dot = sum(
        query_weights[term] * chunk_weights.get(term, 0.0) for term in query_weights
    )
    return dot / (query_norm * chunk_norm)


def test_empty_index_stats_and_search() -> None:
    index = Tfidf()

    assert index.stats == Stats(documents=0, chunks=0, terms=0)
    assert index.search("anything") == []


def test_fit_from_explicit_term_counts_uses_formula_and_normalization() -> None:
    chunks = _corpus_chunks()
    counts = _term_counts()
    document_frequencies = Counter(
        term for chunk_counts in counts.values() for term in chunk_counts
    )
    expected_a = _cosine(
        ["apple", "banana"], counts["doc-a:0"], document_frequencies, len(chunks)
    )
    expected_b = _cosine(
        ["apple", "banana"], counts["doc-b:0"], document_frequencies, len(chunks)
    )

    index = Tfidf()
    index.fit(chunks, counts)
    hits = index.search("apple banana", k=5)

    assert [hit.chunk_id for hit in hits] == ["doc-a:0", "doc-b:0"]
    assert hits[0].score == pytest.approx(expected_a, rel=1e-12, abs=1e-12)
    assert hits[1].score == pytest.approx(expected_b, rel=1e-12, abs=1e-12)
    assert hits[0].snippet == chunks[0].text
    assert hits[0].start_char == 0
    assert hits[0].end_char == 18
    assert index.stats == Stats(documents=3, chunks=3, terms=3)


def test_fit_from_text_tokenizes_and_ranks() -> None:
    index = Tfidf()
    index.fit(_corpus_chunks())

    hits = index.search("apple banana", k=5)

    assert [hit.chunk_id for hit in hits] == ["doc-a:0", "doc-b:0"]
    assert hits[0].score > hits[1].score
    assert hits[0].snippet == "apple apple banana"
    assert hits[0].score <= 1.0 + 1e-12


def test_explicit_term_counts_take_precedence_over_chunk_text() -> None:
    chunk = make_chunk(
        chunk_id="doc-x:0",
        document_id="doc-x",
        file_name="x.txt",
        text="apple",
        start_char=0,
        end_char=5,
    )
    index = Tfidf()

    index.fit([chunk], {"doc-x:0": {"banana": 2}})

    assert [hit.chunk_id for hit in index.search("banana")] == ["doc-x:0"]
    assert index.search("apple") == []
    assert index.stats == Stats(documents=1, chunks=1, terms=1)


def test_unknown_terms_and_empty_query_are_not_errors() -> None:
    index = Tfidf()
    index.fit(_corpus_chunks())

    assert index.search("zebra") == []
    assert index.search("") == []
    assert index.search("   ") == []
    assert index.search("!!!") == []


def test_k_limits_results_and_non_positive_k_returns_empty() -> None:
    index = Tfidf()
    index.fit(_corpus_chunks())

    assert len(index.search("banana cherry", k=1)) == 1
    assert index.search("banana cherry", k=0) == []
    assert index.search("banana cherry", k=-3) == []


def test_ties_are_broken_by_chunk_id_ascending() -> None:
    chunks = [
        make_chunk(
            chunk_id="doc-z:0",
            document_id="doc-z",
            file_name="z.txt",
            text="term",
            start_char=0,
            end_char=4,
        ),
        make_chunk(
            chunk_id="doc-a:0",
            document_id="doc-a",
            file_name="a.txt",
            text="term",
            start_char=0,
            end_char=4,
        ),
    ]
    index = Tfidf()
    index.fit(chunks)

    hits = index.search("term", k=5)

    assert [hit.chunk_id for hit in hits] == ["doc-a:0", "doc-z:0"]
    assert hits[0].score == pytest.approx(hits[1].score)


def test_refit_replaces_previous_state() -> None:
    index = Tfidf()
    old_chunk = make_chunk(
        chunk_id="old:0",
        document_id="old",
        file_name="old.txt",
        text="oldterm",
        start_char=0,
        end_char=7,
    )
    new_chunk = make_chunk(
        chunk_id="new:0",
        document_id="new",
        file_name="new.txt",
        text="newterm",
        start_char=0,
        end_char=7,
    )

    index.fit([old_chunk])
    assert [hit.chunk_id for hit in index.search("oldterm")] == ["old:0"]

    index.fit([new_chunk])

    assert index.search("oldterm") == []
    assert [hit.chunk_id for hit in index.search("newterm")] == ["new:0"]
    assert index.stats == Stats(documents=1, chunks=1, terms=1)
