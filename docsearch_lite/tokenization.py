"""Unicode tokenization for English and Indonesian text."""

from __future__ import annotations

import re
import unicodedata

_TOKEN_PATTERN = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    """Return normalized tokens in text order."""
    normalized_text = unicodedata.normalize("NFKC", text).casefold()
    return _TOKEN_PATTERN.findall(normalized_text)


def count_terms(text: str) -> dict[str, int]:
    """Return raw term frequencies for ``text`` using :func:`tokenize`."""
    counts: dict[str, int] = {}
    for token in tokenize(text):
        counts[token] = counts.get(token, 0) + 1
    return counts
