"""Typed domain errors exposed by the API as a stable error envelope."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar


class DocSearchError(Exception):
    """Base class for expected, client-visible failures."""

    code: ClassVar[str] = "docsearch_error"
    status_code: ClassVar[int] = 500
    default_message: ClassVar[str] = "DocSearch Lite error."

    def __init__(
        self,
        message: str | None = None,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.message = message if message is not None else self.default_message
        self.details: dict[str, Any] = dict(details or {})
        super().__init__(self.message)


class InvalidIngestPathError(DocSearchError):
    code = "invalid_ingest_path"
    status_code = 400
    default_message = "Ingest path must be an existing directory."


class IngestPathNotFoundError(DocSearchError):
    code = "ingest_path_not_found"
    status_code = 404
    default_message = "Ingest path does not exist."


class IngestPathNotReadableError(DocSearchError):
    code = "ingest_path_not_readable"
    status_code = 403
    default_message = "Ingest path cannot be read."


class FileUnreadableError(DocSearchError):
    code = "file_unreadable"
    status_code = 422
    default_message = "File cannot be read."


class FileDecodeError(DocSearchError):
    code = "file_decode_error"
    status_code = 422
    default_message = "File is not valid UTF-8 text."


class EmptyFileError(DocSearchError):
    code = "file_empty"
    status_code = 422
    default_message = "File is empty or contains only whitespace."


class FileTooLargeError(DocSearchError):
    code = "file_too_large"
    status_code = 422
    default_message = "File exceeds the maximum allowed size."


class EmptyQueryError(DocSearchError):
    code = "empty_query"
    status_code = 400
    default_message = "Query must contain at least one searchable token."


class InvalidKError(DocSearchError):
    code = "invalid_k"
    status_code = 400
    default_message = "k must be an integer between 1 and 50."


class DocumentNotFoundError(DocSearchError):
    code = "document_not_found"
    status_code = 404
    default_message = "Document not found."


class EmptyQuestionError(DocSearchError):
    code = "empty_question"
    status_code = 400
    default_message = "Question must contain at least one searchable token."


class LlmDisabledError(DocSearchError):
    code = "llm_disabled"
    status_code = 503
    default_message = "LLM answering is disabled."


class LlmUnavailableError(DocSearchError):
    code = "llm_unavailable"
    status_code = 503
    default_message = "Local LLM is unavailable."

