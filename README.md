# DocSearch Lite

Offline document search: point it at a folder of `.txt`/`.md` files and search
the chunks over HTTP. Ranking is hand-written TF-IDF, no search library.

## Run

```bash
uv sync
uv run python -m docsearch_lite
```

Service listens on http://127.0.0.1:8000. The index is rebuilt from SQLite on
startup, so ingestion survives a restart.

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H 'Content-Type: application/json' -d '{"path":"./sample_data"}'

curl 'http://127.0.0.1:8000/search?q=sliding%20window&k=2'
curl 'http://127.0.0.1:8000/health'
```

## Test

```bash
uv run pytest -q
```

## Endpoints

| Endpoint | What it does |
|---|---|
| `POST /ingest` | Ingest a folder, return document and chunk counts |
| `GET /search?q=...&k=5` | Top-k chunks with score and character offsets |
| `GET /documents/{id}` | Document text and its chunks |
| `GET /health` | Status and index size |

Errors come back as `{"error": {"code", "message", "details"}}`.
