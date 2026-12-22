"""TF-IDF index kept in memory."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from .models import Chunk, SearchHit, Stats
from .tokenization import count_terms


def _weights(counts: Mapping[str, int], idf: Mapping[str, float]) -> dict[str, float]:
    """Sublinear tf times idf, then L2 normalized."""
    weights: dict[str, float] = {}
    for term in sorted(counts):
        count = counts[term]
        if count <= 0 or term not in idf:
            continue
        weights[term] = (1.0 + math.log(count)) * idf[term]

    norm = math.sqrt(sum(value * value for value in weights.values()))
    if norm == 0.0:
        return {}
    return {term: value / norm for term, value in weights.items()}


class Tfidf:
    """Cosine similarity over L2-normalized tf-idf vectors."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.vectors: list[dict[str, float]] = []
        self.idf: dict[str, float] = {}
        self._stats = Stats(documents=0, chunks=0, terms=0)

    @property
    def stats(self) -> Stats:
        return self._stats

    def fit(
        self,
        chunks: Sequence[Chunk],
        term_counts: Mapping[str, Mapping[str, int]] | None = None,
    ) -> None:
        """Rebuild the index from chunks and their raw term counts."""
        chunk_list = list(chunks)
        if term_counts is None:
            counts = [count_terms(chunk.text) for chunk in chunk_list]
        else:
            counts = [dict(term_counts.get(chunk.chunk_id, {})) for chunk in chunk_list]

        doc_freq: dict[str, int] = {}
        for per_chunk in counts:
            for term in sorted(per_chunk):
                if per_chunk[term] > 0:
                    doc_freq[term] = doc_freq.get(term, 0) + 1

        n_chunks = len(chunk_list)
        self.idf = {
            term: math.log((n_chunks + 1) / (doc_freq[term] + 1)) + 1.0
            for term in sorted(doc_freq)
        }
        self.chunks = chunk_list
        self.vectors = [_weights(per_chunk, self.idf) for per_chunk in counts]
        self._stats = Stats(
            documents=len({chunk.document_id for chunk in chunk_list}),
            chunks=n_chunks,
            terms=len(self.idf),
        )

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        """Top-k chunks by cosine similarity, ties broken by chunk id."""
        if k <= 0 or not self.chunks:
            return []

        query_vector = _weights(count_terms(query), self.idf)
        if not query_vector:
            return []

        scored: list[tuple[float, Chunk]] = []
        for chunk, vector in zip(self.chunks, self.vectors, strict=False):
            score = sum(
                query_vector[term] * vector.get(term, 0.0)
                for term in sorted(query_vector)
            )
            if score > 0.0:
                scored.append((score, chunk))

        scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        return [
            SearchHit(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                file_name=chunk.file_name,
                snippet=chunk.text,
                score=score,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
            )
            for score, chunk in scored[:k]
        ]
