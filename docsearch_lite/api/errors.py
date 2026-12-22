"""Exception handlers that keep every API error in one envelope."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..errors import DocSearchError

logger = logging.getLogger(__name__)


def _error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "details": details or {},
            }
        },
    )


async def _handle_docsearch_error(
    _request: Request, exc: DocSearchError
) -> JSONResponse:
    return _error_response(
        status_code=exc.status_code,
        code=exc.code,
        message=exc.message,
        details=exc.details,
    )


async def _handle_validation_error(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    return _error_response(
        status_code=422,
        code="validation_error",
        message="Request validation failed.",
        details={"errors": jsonable_encoder(exc.errors())},
    )


async def _handle_http_error(
    _request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    return _error_response(
        status_code=exc.status_code,
        code="http_error",
        message=str(exc.detail),
        details={},
    )


async def _handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled DocSearch Lite error", exc_info=exc)
    return _error_response(
        status_code=500,
        code="internal_error",
        message="Internal server error.",
        details={},
    )


def install_error_handlers(app: FastAPI) -> None:
    """Register handlers for domain, validation, HTTP, and unexpected errors."""
    app.add_exception_handler(DocSearchError, _handle_docsearch_error)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(StarletteHTTPException, _handle_http_error)
    app.add_exception_handler(Exception, _handle_unexpected_error)
