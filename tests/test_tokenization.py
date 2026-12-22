"""Tests for Unicode normalization, tokenization, and term counts."""

from __future__ import annotations

import pytest

from docsearch_lite.tokenization import count_terms, tokenize


@pytest.mark.parametrize("text", ["", " ", "!!! ... ---", "\n\t"])
def test_empty_and_punctuation_only_tokenization(text: str) -> None:
    assert tokenize(text) == []


def test_tokenize_english_punctuation_apostrophe_and_underscore() -> None:
    assert tokenize("Hello, WORLD! don't stop_believing 42.") == [
        "hello",
        "world",
        "don",
        "t",
        "stop",
        "believing",
        "42",
    ]


def test_tokenize_indonesian_keeps_stopwords_and_digits() -> None:
    assert tokenize("Pencarian Arsip — di Jakarta, 2026.") == [
        "pencarian",
        "arsip",
        "di",
        "jakarta",
        "2026",
    ]


def test_tokenize_preserves_duplicates_and_nfkc_forms() -> None:
    assert tokenize("ＦＵＬＬ full FULL café Café") == [  # noqa: RUF001
        "full",
        "full",
        "full",
        "café",
        "café",
    ]


def test_tokenize_does_not_remove_diacritics() -> None:
    assert tokenize("café naïve") == ["café", "naïve"]


def test_tokenize_splits_decimal_and_hyphenated_tokens() -> None:
    assert tokenize("3.14 state-of-the-art") == [
        "3",
        "14",
        "state",
        "of",
        "the",
        "art",
    ]


def test_no_stopword_removal() -> None:
    tokens = tokenize("the and di dan in on")
    assert tokens == ["the", "and", "di", "dan", "in", "on"]


def test_count_terms_counts_casefolded_tokens() -> None:
    assert count_terms("Go go GO, stop! go") == {"go": 4, "stop": 1}


def test_count_terms_empty_text() -> None:
    assert count_terms(" \n !!! ") == {}
