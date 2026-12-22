# syntax=docker/dockerfile:1
#
# DocSearch Lite container image.
#
#   base : runtime image, production dependencies only, non-root user
#   test : adds dev dependencies, tests, and sample data
#
# Build and run with `docker compose up --build` (see docker-compose.yml).

FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS base

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies are copied first so the lockfile layer is cached across code edits.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

COPY docsearch_lite ./docsearch_lite
COPY README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# /data holds the SQLite database. Docker initialises a fresh named volume with
# this directory's ownership, so the non-root user can write to it.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /data \
    && chown appuser:appuser /data

USER appuser

ENV DOCSEARCH_HOST=0.0.0.0 \
    DOCSEARCH_PORT=8000 \
    DOCSEARCH_DB_PATH=/data/docsearch.db

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=5 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["python", "-m", "docsearch_lite"]


FROM base AS test

USER root

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen

COPY tests ./tests
COPY sample_data ./sample_data

USER appuser

CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
