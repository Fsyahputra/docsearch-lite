"""Pydantic request/response models for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt


class IngestRequest(BaseModel):
    """JSON body for ``POST /ingest``."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        description="Folder path, relative to the server cwd or absolute."
    )


class IngestResponse(BaseModel):
    """Counts for the documents and chunks handled by this request."""

    documents: int = Field(ge=0)
    chunks: int = Field(ge=0)


class SearchHitResponse(BaseModel):
    """One ranked chunk."""

    chunk_id: str
    document_id: str
    file_name: str
    snippet: str
    score: float
    start_char: int
    end_char: int


class SearchResponse(BaseModel):
    """Search response; results are already ranked."""

    query: str
    k: int
    results: list[SearchHitResponse]


class DocumentChunkResponse(BaseModel):
    """Chunk metadata inside a document detail response."""

    chunk_id: str
    ordinal: int
    text: str
    start_char: int
    end_char: int


class DocumentResponse(BaseModel):
    """Full normalized document text plus ordered chunks."""

    document_id: str
    file_name: str
    source_path: str
    text: str
    chunks: list[DocumentChunkResponse]


class IndexStatsResponse(BaseModel):
    """In-memory index size."""

    documents: int = Field(ge=0)
    chunks: int = Field(ge=0)
    terms: int = Field(ge=0)


class HealthResponse(BaseModel):
    """Liveness plus current index size; no external dependency probes."""

    status: Literal["ok"]
    index: IndexStatsResponse


class AskRequest(BaseModel):
    """JSON body for the optional ``POST /ask`` endpoint."""

    model_config = ConfigDict(extra="forbid")

    question: str
    k: StrictInt = 5


class AskCitationResponse(BaseModel):
    """A retrieved chunk cited by an answer."""

    chunk_id: str
    document_id: str
    file_name: str
    snippet: str


class AskResponse(BaseModel):
    """Answer text and the only chunks it may cite."""

    answer: str
    citations: list[AskCitationResponse]


class ErrorDetail(BaseModel):
    """Stable machine-readable error payload."""

    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Every expected API error uses this envelope."""

    error: ErrorDetail
