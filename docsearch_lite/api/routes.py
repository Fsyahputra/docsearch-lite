"""HTTP routes: thin translation between JSON and SearchService."""

from __future__ import annotations

import re
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BeforeValidator

from ..models import Stats
from ..service import SearchService
from .schemas import (
    AskCitationResponse,
    AskRequest,
    AskResponse,
    DocumentChunkResponse,
    DocumentResponse,
    HealthResponse,
    IndexStatsResponse,
    IngestRequest,
    IngestResponse,
    SearchHitResponse,
    SearchResponse,
)

router = APIRouter()


def get_service(request: Request) -> SearchService:
    """Resolve the process-wide service stored on FastAPI app state."""
    return request.app.state.service


ServiceDep = Annotated[SearchService, Depends(get_service)]

_INTEGER_QUERY_PATTERN = re.compile(r"[+-]?\d+")


def _parse_integer_query(value: object) -> int:
    """Accept integer query syntax without coercing floats or booleans."""
    if isinstance(value, bool):
        raise ValueError("k must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and _INTEGER_QUERY_PATTERN.fullmatch(value.strip()):
        return int(value)
    raise ValueError("k must be an integer")


_IntegerQuery = Annotated[int, BeforeValidator(_parse_integer_query)]


@router.post("/ingest", response_model=IngestResponse)
def ingest_documents(payload: IngestRequest, service: ServiceDep) -> IngestResponse:
    """Ingest a folder recursively, atomically, then rebuild the index."""
    result = service.ingest(payload.path)
    return IngestResponse(documents=result.documents, chunks=result.chunks)


@router.get("/search", response_model=SearchResponse)
def search_documents(
    service: ServiceDep,
    q: str = Query(description="Search query."),
    k: Annotated[
        _IntegerQuery,
        Query(description="Maximum number of chunk hits (1-50)."),
    ] = 5,
) -> SearchResponse:
    """Search indexed chunks and return the ranked hits."""
    hits = service.search(q, k)
    return SearchResponse(
        query=q,
        k=k,
        results=[
            SearchHitResponse(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                file_name=hit.file_name,
                snippet=hit.snippet,
                score=hit.score,
                start_char=hit.start_char,
                end_char=hit.end_char,
            )
            for hit in hits
        ],
    )


@router.get("/documents/{document_id}", response_model=DocumentResponse)
def get_document(document_id: str, service: ServiceDep) -> DocumentResponse:
    """Return a document and its chunks in ordinal order."""
    detail = service.get_document(document_id)
    return DocumentResponse(
        document_id=detail.document.document_id,
        file_name=detail.document.file_name,
        source_path=detail.document.source_path,
        text=detail.document.text,
        chunks=[
            DocumentChunkResponse(
                chunk_id=chunk.chunk_id,
                ordinal=chunk.ordinal,
                text=chunk.text,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
            )
            for chunk in detail.chunks
        ],
    )


@router.get("/health", response_model=HealthResponse)
def health(service: ServiceDep) -> HealthResponse:
    """Report liveness and current in-memory index size."""
    stats: Stats = service.health()
    return HealthResponse(
        status="ok",
        index=IndexStatsResponse(
            documents=stats.documents,
            chunks=stats.chunks,
            terms=stats.terms,
        ),
    )


@router.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, service: ServiceDep) -> AskResponse:
    """Answer a question from retrieved chunks using the local LLM."""
    answer = service.ask(payload.question, payload.k)
    return AskResponse(
        answer=answer.answer,
        citations=[
            AskCitationResponse(
                chunk_id=citation.chunk_id,
                document_id=citation.document_id,
                file_name=citation.file_name,
                snippet=citation.snippet,
            )
            for citation in answer.citations
        ],
    )
