"""Deterministic word-window chunking."""

from __future__ import annotations

import re

from .models import Chunk, Document
from .ids import chunk_id_for

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100

_WORD_PATTERN = re.compile(r"\S+")


def split_chunks(
    document: Document,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split ``document.text`` into ordered chunks with character offsets."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    words = [
        (match.start(), match.end())
        for match in _WORD_PATTERN.finditer(document.text)
    ]
    chunks: list[Chunk] = []
    i = 0
    ordinal = 0

    while i < len(words):
        j = i
        while (
            j + 1 < len(words)
            and words[j + 1][1] - words[i][0] <= chunk_size
        ):
            j += 1

        start = words[i][0]
        end = words[j][1]
        chunks.append(
            Chunk(
                chunk_id=chunk_id_for(document.document_id, ordinal),
                document_id=document.document_id,
                file_name=document.file_name,
                ordinal=ordinal,
                text=document.text[start:end],
                start_char=start,
                end_char=end,
            )
        )
        ordinal += 1

        if j == len(words) - 1:
            break

        boundary = words[j][1] - chunk_overlap
        next_i = j + 1
        for t in range(i + 1, j + 1):
            if words[t][0] >= boundary:
                next_i = t
                break
        i = next_i

    return chunks
