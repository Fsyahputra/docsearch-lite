# Evidence

Captured on 22 and 23 December 2026 (WIB) from this branch, running the Docker
Compose stack on a local machine. The captures use port 18012 because port 8000
was already taken by another process here; the default is 8000
(`DOCSEARCH_HTTP_PORT`).

Each endpoint is shown twice: the terminal output that can be copied, and a
screenshot of the same request in the Swagger UI at `/docs`. JSON in the terminal
blocks is pretty-printed for reading; the service returns the same fields on one
line.

## 1. Tests and lint

```
$ uv run pytest -q
........................................................................ [ 54%]
...........................................................              [100%]

=============================== warnings summary ===============================
.venv/lib/python3.13/site-packages/fastapi/testclient.py:1
  .../fastapi/testclient.py:1: StarletteDeprecationWarning: Using `httpx` with
  `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
132 passed, 1 warning in 3.62s

$ uv run ruff check .
All checks passed!

$ uv run ruff format --check .
33 files already formatted
```

The single warning comes from Starlette's test client, not from project code.

## 2. Start the stack and index the sample data

```
$ docker compose down -v
$ DOCSEARCH_HTTP_PORT=18012 docker compose up -d --build app

$ curl 'http://127.0.0.1:18012/health'
{
    "status": "ok",
    "index": {
        "documents": 0,
        "chunks": 0,
        "terms": 0
    }
}

$ curl -X POST 'http://127.0.0.1:18012/ingest' \
    -H 'Content-Type: application/json' -d '{"path":"./sample_data"}'
{
    "documents": 6,
    "chunks": 6
}

$ curl 'http://127.0.0.1:18012/health'
{
    "status": "ok",
    "index": {
        "documents": 6,
        "chunks": 6,
        "terms": 172
    }
}
```

`sample_data` holds six short documents: three in English, three in Indonesian.
Each of them fits in a single chunk, which is why the document and chunk counts
are the same here.

## 3. Endpoints

### POST /ingest

![POST /ingest returning 200 with six documents and six chunks](docs/evidence/01-ingest.png)

The counts are for the request, not for the whole store: ingesting the same folder
again returns `6 / 6` again and leaves the index at six documents, because chunks
are keyed by document id and ordinal.

### GET /search (English)

![GET /search for "sliding window" returning one ranked chunk](docs/evidence/02-search-english.png)

`k=2` asks for at most two chunks; only one chunk in the collection matches either
token, so a single hit comes back. Each hit carries the document id and file name
for grouping, the snippet, the score, and the character offsets in the source
document (`0` to `248` here).

### GET /search (Indonesian)

```
$ curl 'http://127.0.0.1:18012/search?q=pencarian%20arsip&k=2'
{
    "query": "pencarian arsip",
    "k": 2,
    "results": [
        {
            "chunk_id": "34e9368b9d05c5c886bf6fa79f81a8b626d522b3a5823f3b38ce4d85667b25c0:0",
            "document_id": "34e9368b9d05c5c886bf6fa79f81a8b626d522b3a5823f3b38ce4d85667b25c0",
            "file_name": "pencarian_arsip.txt",
            "snippet": "Pencarian Arsip Offline\n\nArsip dapat disimpan di perangkat yang sama dengan aplikasi. Pencarian arsip memakai teks yang sudah tersimpan sehingga pengguna tetap dapat menemukan catatan tanpa koneksi internet. Judul yang ringkas membantu pemeriksaan hasil.",
            "score": 0.4458119212844278,
            "start_char": 0,
            "end_char": 254
        },
        {
            "chunk_id": "d5459fcfa326db74db89676470653f70a0082d81b0e958817dcf80ef82a14b4f:0",
            "document_id": "d5459fcfa326db74db89676470653f70a0082d81b0e958817dcf80ef82a14b4f",
            "file_name": "potongan_paragraf.txt",
            "snippet": "Potongan Paragraf\n\nTeks panjang dibagi menjadi potongan paragraf agar lebih mudah diperiksa. Setiap potongan menyimpan posisi awal dan akhir, sementara jeda kecil pada batas membantu menjaga konteks. Hasil pencarian dapat ditelusuri kembali ke potongan yang sesuai.",
            "score": 0.08720146398293066,
            "start_char": 0,
            "end_char": 265
        }
    ]
}
```

The same query in Indonesian returns two hits with different scores: the archive
note matches both query terms, the paragraph note matches one. Ranking is by
score, not by file order.

### GET /documents/{document_id}

![GET /documents/{document_id} returning the full text and its chunk](docs/evidence/03-document.png)

The response keeps the normalised text (including the trailing newline of the
source file) and repeats the chunk boundaries, so a hit from `/search` can be
traced back to the exact characters it came from.

### GET /health

![GET /health returning ok with six documents, six chunks and 172 terms](docs/evidence/04-health.png)

The term count is the size of the vocabulary after tokenisation, so it moves when
documents are added even if the document count does not.

## 4. Error responses

All errors use one envelope: `{"error": {"code", "message", "details"}}`.

Empty or whitespace-only query, HTTP 400:

![GET /search with a whitespace query returning 400 empty_query](docs/evidence/05-error-empty-query.png)

Unknown document, HTTP 404:

![GET /documents/does-not-exist returning 404 document_not_found](docs/evidence/06-error-not-found.png)

`k` outside 1-50, HTTP 400:

```
$ curl 'http://127.0.0.1:18012/search?q=tfidf&k=0'
{
    "error": {
        "code": "invalid_k",
        "message": "k must be an integer between 1 and 50.",
        "details": {}
    }
}
```

Request body missing a required field, HTTP 422:

```
$ curl -X POST 'http://127.0.0.1:18012/ingest' \
    -H 'Content-Type: application/json' -d '{}'
{
    "error": {
        "code": "validation_error",
        "message": "Request validation failed.",
        "details": {
            "errors": [
                {
                    "type": "missing",
                    "loc": ["body", "path"],
                    "msg": "Field required",
                    "input": {}
                }
            ]
        }
    }
}
```

File above the size limit, HTTP 422. The file was created inside the container at
`/tmp/oversized/oversized.txt` (1.2 MB) and then ingested:

```
$ curl -X POST 'http://127.0.0.1:18012/ingest' \
    -H 'Content-Type: application/json' -d '{"path":"/tmp/oversized"}'
{
    "error": {
        "code": "file_too_large",
        "message": "File exceeds the maximum allowed size.",
        "details": {
            "path": "oversized.txt",
            "max_bytes": 1000000
        }
    }
}
```

That failed ingest leaves the index untouched, which is the atomicity claim in the
README:

```
$ curl 'http://127.0.0.1:18012/health'
{
    "status": "ok",
    "index": {
        "documents": 6,
        "chunks": 6,
        "terms": 172
    }
}
```

## 5. Persistence across a restart

```
$ docker compose restart app

$ curl 'http://127.0.0.1:18012/health'
{
    "status": "ok",
    "index": {
        "documents": 6,
        "chunks": 6,
        "terms": 172
    }
}

$ curl 'http://127.0.0.1:18012/documents/53d58bd3e85fca9afbf93467421f77e6779248efe49a8e15706840c9a296694e'
{
    "document_id": "53d58bd3e85fca9afbf93467421f77e6779248efe49a8e15706840c9a296694e",
    "file_name": "tfidf_ranking.txt",
    "source_path": "english/tfidf_ranking.txt",
    "text": "TF-IDF Ranking\n\nTerm frequency shows how often a word appears in one chunk. Inverse document frequency gives rare words more weight across the collection. Combined with normalization, these signals help a useful result rise above common filler words.\n",
    "chunks": [
        {
            "chunk_id": "53d58bd3e85fca9afbf93467421f77e6779248efe49a8e15706840c9a296694e:0",
            "ordinal": 0,
            "text": "TF-IDF Ranking\n\nTerm frequency shows how often a word appears in one chunk. Inverse document frequency gives rare words more weight across the collection. Combined with normalization, these signals help a useful result rise above common filler words.",
            "start_char": 0,
            "end_char": 250
        }
    ]
}
```

The document and chunk rows come back from SQLite after the container restart, and
the TF-IDF structures are rebuilt from them on startup rather than stored.

## 6. Optional `/ask` against a local Ollama

`/ask` is off by default. This capture runs the override file with
`DOCSEARCH_LLM_ENABLED=true` and the host's Ollama (`qwen2.5:0.5b`):

![POST /ask returning an answer with one citation](docs/evidence/07-ask.png)

The model writes only the answer text. The `citations` array is assembled by the
service from the chunks it retrieved, so citation ids are always real chunk ids,
whatever the model says. The answer wording varies between runs: with a 0.5B model
it can be vague or repeat a phrase from the context, which is noted as a known
limitation in the README.

The core endpoints do not depend on this. With the default compose file there is
no Ollama call at all, and `/ask` refuses the request instead of trying:

```
$ curl -X POST 'http://127.0.0.1:18012/ask' \
    -H 'Content-Type: application/json' -d '{"question":"hello","k":1}'
{"error": {"code": "llm_disabled", "message": "LLM answering is disabled.", "details": {}}}
```

That response was captured with the core compose file (HTTP 503).

## 7. Reproducing this

```bash
make test                       # 132 tests
make up                         # docker compose up --build, port 8000
# then: curl -X POST localhost:8000/ingest -d '{"path":"./sample_data"}'
make docker-llm                 # + local Ollama, /ask enabled
```

The Swagger UI is at `/docs` on the same port for any of the two commands.

## 8. Notes about these captures

- Screenshots are cropped to the operation under test; the Swagger documentation
  tables below each response were removed, and nothing inside a response body was
  cut.
- Long JSON strings wrap at the edge of the response panel. That is the UI
  wrapping the text, not a truncated value.
- The corpus is six short documents, one chunk each. That is enough to show
  ranking, offsets and persistence, not enough to say anything about relevance at
  scale.
