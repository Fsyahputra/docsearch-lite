"""FastAPI application factory and global ASGI app."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .. import __version__
from ..adapters.ollama import OllamaChatClient
from ..adapters.sqlite import SQLiteIndexStore
from ..config import Settings
from ..tfidf import Tfidf
from ..service import SearchService
from .errors import install_error_handlers
from .routes import router


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize the store and rebuild the index before serving."""
    _app.state.service.initialize()
    yield


def build_service(settings: Settings) -> SearchService:
    store = SQLiteIndexStore(settings.db_path)
    index = Tfidf()
    llm = (
        OllamaChatClient(
            settings.ollama_base_url,
            settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
        )
        if settings.llm_enabled
        else None
    )
    return SearchService(settings=settings, store=store, index=index, llm=llm)


def create_app(
    settings: Settings | None = None,
    service: SearchService | None = None,
) -> FastAPI:
    """Build an application with injectable settings/service for tests."""
    resolved_settings = settings if settings is not None else Settings.from_env()
    resolved_service = (
        service if service is not None else build_service(resolved_settings)
    )
    application = FastAPI(
        title="DocSearch Lite",
        version=__version__,
        description="Offline document search with a manual TF-IDF core.",
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.service = resolved_service
    install_error_handlers(application)
    application.include_router(router)
    return application


app = create_app()
