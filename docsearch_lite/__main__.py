"""Run the HTTP service with ``python -m docsearch_lite``."""

from __future__ import annotations

from .config import Settings


def main() -> None:
    """Start Uvicorn using host/port from the environment."""
    import uvicorn

    settings = Settings.from_env()
    uvicorn.run(
        "docsearch_lite.api.app:app",
        host=settings.host,
        port=settings.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
