# DocSearch Lite

Offline document search: point it at a folder of text files, it splits them into
chunks and ranks them with a hand-written TF-IDF index behind an HTTP API. The
core service makes no network calls at runtime; the optional `/ask` endpoint uses
a local Ollama model and is off by default.

- **Stack:** Python 3.13, FastAPI, SQLite, no search library.
- **Ranking:** manual TF-IDF with sublinear term frequency, smoothed IDF, and
  L2-normalised cosine similarity.
- **Storage:** SQLite keeps documents, chunks, and raw term counts; the in-memory
  index is rebuilt from it at startup and after every ingest.
- **Done as stretch goals:** persistence, `/ask` over a self-hosted model, CI.
- **Also here:** [`ARCHITECTURE.md`](ARCHITECTURE.md),
  [`EVIDENCE.md`](EVIDENCE.md) (real outputs), [`AI_USAGE.md`](AI_USAGE.md).

## Quick start

```bash
docker compose up --build
```

The service listens on <http://127.0.0.1:8000>. Ingest the bundled corpus, then
search it:

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H 'Content-Type: application/json' -d '{"path":"./sample_data"}'
# {"documents":6,"chunks":6}

curl 'http://127.0.0.1:8000/search?q=sliding%20window&k=2'
curl 'http://127.0.0.1:8000/health'
```

One command runs the tests, inside the same image:

```bash
docker compose --profile test run --rm test
```

Index data lives in the `docsearch-data` named volume, so a restart keeps the
corpus; `docker compose down -v` deletes it.

### Without Docker

```bash
uv sync
make run          # uv run python -m docsearch_lite
make test         # uv run pytest -q
```

`make check` also runs `compileall` before the tests.

### Optional self-hosted answers

`/ask` stays off unless it is enabled and a local model is reachable:

```bash
ollama pull qwen2.5:0.5b
docker compose -f docker-compose.yml -f docker-compose.llm.yml up --build
```

The override joins the host network namespace because the client only accepts
loopback URLs (`127.0.0.1`, `localhost`, `::1`). No request leaves the machine.
Without Ollama the core endpoints are unchanged.

## API

| Endpoint | Behaviour |
|---|---|
| `POST /ingest` | Ingest a folder recursively and atomically. Returns the documents and chunks handled by this request. |
| `GET /search?q=...&k=5` | Top-k chunks with `document_id`, `file_name`, `snippet`, `score`, and `start_char`/`end_char` offsets in the source document. |
| `GET /documents/{id}` | Document metadata, full text, and its chunks in ordinal order. |
| `GET /health` | Status and in-memory index size (`documents`, `chunks`, `terms`). |
| `POST /ask` | Optional. Sends the top chunks to a local model and returns an answer with citations. |

Every error uses one envelope with a stable code:

```json
{"error": {"code": "empty_query", "message": "Query must contain at least one searchable token.", "details": {}}}
```

`/docs` serves the generated OpenAPI UI. Codes: `validation_error` (422),
`http_error` (unknown route), `invalid_ingest_path` (400),
`ingest_path_not_found` (404), `ingest_path_not_readable` (403),
`file_unreadable` / `file_decode_error` / `file_empty` / `file_too_large` (422),
`empty_query` / `invalid_k` (400), `document_not_found` (404),
`empty_question` (400), `llm_disabled` / `llm_unavailable` (503).

## How ranking works

For chunk `c` and term `t`, with `N` chunks in the index and `df(t)` chunks that
contain the term:

```text
idf(t)      = ln((N + 1) / (df(t) + 1)) + 1
w(t, c)     = (1 + ln(tf(t, c))) * idf(t)
score(q, c) = cosine(l2(w(q)), l2(w(c)))
```

`tf` is the raw count of the term inside the chunk. The logarithm keeps a word
repeated twenty times from dominating the chunk; the `+1` inside the IDF keeps a
term that appears everywhere from scoring zero; L2 normalisation makes scores
comparable between long and short chunks. A query is scored the same way, and
only chunks with a positive score are returned, sorted by score and then by
`chunk_id` so the same corpus always produces the same response.

Why hand-written instead of a library: the assignment is as much "explain the
ranking" as "have a ranking", and forty lines with exact-score tests are easier to
defend than a dependency. BM25 would be the better choice for long, uneven
documents; chunks here are capped at 800 characters, so its length penalty and
saturation term buy little. That trade-off is recorded in
[`ARCHITECTURE.md`](ARCHITECTURE.md).

## How text is handled

NFKC normalisation, `casefold()`, then maximal runs of word characters
(`[^\W_]+`). One rule covers English and Indonesian: `Café` and `CAFÉ` fold to the
same token, punctuation splits, and Indonesian affixes stay part of the word.

No stopword list and no stemming, on purpose:

- a stopword list is language-specific and gets mixed-language text wrong;
- in a short query the only term may be a common word (`di`, `the`);
- IDF already down-weights terms that appear in every chunk.

The cost is worth stating plainly: `TF-IDF` is indexed as `tf` and `idf`, and
`tfidf` does not match `TF-IDF`. A query has to use the same word forms as the
documents.

## How chunking works

Word windows of 800 characters with 100 characters of overlap. A chunk never cuts
a word: the overlap is a target, snapped to the next word boundary, so the real
overlap can be smaller. Offsets are character offsets into the document text,
which is what `/search` returns and what `/documents/{id}` can slice.

- 800 characters is roughly 120 English words: long enough to hold an argument,
  short enough to stay a useful snippet.
- Word windows instead of paragraphs because `.txt`/`.md` corpora have wildly
  uneven paragraph lengths; windows give predictable memory and latency.
- Cost: a fact straddling a boundary can be split. The overlap is there for that,
  and it duplicates some text and can produce near-duplicate hits.

## Storage

SQLite is the source of truth for raw data: `documents`, `chunks`,
`term_counts`. TF-IDF weights are not stored, because they depend on collection
statistics (`N`, `df`) and would be stale after every change. Lifecycle:

1. ingest validates and reads every candidate file, then writes all documents in
   one transaction;
2. after the commit, the snapshot is loaded and the in-memory index is rebuilt;
3. `/search` and `/health` read the index, `/documents/{id}` reads SQLite.

A full rebuild is milliseconds at this size and keeps the code honest. It is also
the first thing to replace when the corpus grows.

## Failure modes

| Failure | Behaviour | Why |
|---|---|---|
| Empty or whitespace query | `400 empty_query` | A query that cannot match is a client error |
| `k` outside 1-50 | `400 invalid_k` | Keeps response size and scoring cost bounded |
| Unknown `document_id` | `404 document_not_found` with `details.document_id` | IDs are opaque; echo what was asked for |
| Missing or extra body fields | `422 validation_error` with field errors | Reject early instead of guessing |
| Ingest path missing / not a directory | `404 ingest_path_not_found` / `400 invalid_ingest_path` | Path problems are not content problems |
| One file unreadable, non-UTF-8, empty, or above the size limit | `422` with a `file_*` code and `details.path`; nothing is written | Fail-fast keeps the index consistent with what was read |
| Directory cannot be listed | `403 ingest_path_not_readable` | Report the path instead of swallowing it |
| SQLite file missing at startup | Created, empty index served | A first run is normal |
| SQLite corrupt at startup | Process exits | Serving an empty index over a broken database would hide data loss |
| Rebuild fails after a commit | `500`; raw rows stay committed; next start rebuilds | Commit-then-rebuild cannot corrupt storage |
| Disk full during upsert | Transaction rolls back | No half-written documents |
| Ollama down, slow, or malformed | `503 llm_unavailable`; core endpoints unaffected | The optional feature must not take the core down |
| Ollama enabled but off | `503 llm_disabled` | Explicit, not a silent fallback |
| No chunk matches a question | `200` with `No relevant documents found.`, no model call | Saves a pointless round-trip |

## Tests

**132 tests, about 3.5 s.** Each file covers one area:

| File | What it asserts |
|---|---|
| `test_tokenization.py` | NFKC + casefold, punctuation and underscore splitting, Indonesian tokens, no stopword removal, raw counts |
| `test_chunking.py` | Window example, word-boundary snapping, zero overlap, offsets across newlines, oversized single word, invalid config |
| `test_tfidf.py` | Formula and normalisation, stored counts vs derived counts, unknown terms, `k` bounds, tie-break order, refit replaces state |
| `test_sqlite_store.py` | Schema, idempotent init, upsert and cascade, ordering, rollback, a new instance reads the snapshot |
| `test_usecases.py` | Recursive ingest, hidden and symlink rules, replacing a file, size boundary, fail-fast with no writes, error mapping, rebuild after commit, `/ask` flow |
| `test_api.py` | End to end over HTTP with real SQLite: ingest, search, document, restart, error envelopes, LLM availability |
| `test_config.py` | Defaults, overrides, loopback-only URLs, ranges, boolean forms |
| `test_ingest_concurrency.py` | Two overlapping ingests leave the published index in sync with the committed snapshot |
| `test_ids_domain.py`, `test_ollama_adapter.py` | Deterministic IDs and offsets; request shape and failure mapping of the LLM client |

CI builds both image stages and runs the suite plus ruff on every push
(`.github/workflows/ci.yml`). Real outputs for every endpoint, including a
container restart and the Ollama path, are in [`EVIDENCE.md`](EVIDENCE.md).

## Configuration

Everything comes from environment variables; `.env` is not loaded implicitly.
[`.env.example`](.env.example) lists the whole set.

| Variable | Default | Notes |
|---|---|---|
| `DOCSEARCH_DB_PATH` | `./docsearch.db` | SQLite file, parent directory is created |
| `DOCSEARCH_CHUNK_SIZE` | `800` | characters, must be greater than 0 |
| `DOCSEARCH_CHUNK_OVERLAP` | `100` | characters, `0 <= overlap < size` |
| `DOCSEARCH_MAX_FILE_BYTES` | `1000000` | larger files fail with `file_too_large` |
| `DOCSEARCH_LLM_ENABLED` | `false` | turns `/ask` on |
| `DOCSEARCH_OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | loopback only, no credentials |
| `DOCSEARCH_OLLAMA_MODEL` | `qwen2.5:0.5b` | must already be pulled |
| `DOCSEARCH_OLLAMA_TIMEOUT_SECONDS` | `30` | request timeout |
| `DOCSEARCH_HOST` / `DOCSEARCH_PORT` | `127.0.0.1` / `8000` | bind address for `python -m docsearch_lite` |
| `DOCSEARCH_HTTP_PORT` | `8000` | host port published by Compose |

Invalid values fail at startup, not on the first request.

## Assumptions

- "Ingest documents" is a server-side folder path, not a browser upload; the
  brief allows either. `/ingest` validates the path and walks it recursively.
- Documents are UTF-8 text (`.txt`, `.md`, `.markdown`). PDF, DOCX, and OCR are
  out of scope.
- One process serves requests and owns the index: one uvicorn worker, one writer
  on SQLite.
- The deployment is trusted and local. There is no authentication and the corpus
  is not tenant-scoped.
- 800/100 chunking is tuned for short policy-style documents like the sample
  corpus.

## Known limitations

- **Document IDs are machine-local.** `document_id` is `sha256(absolute path)`, so
  moving the corpus changes IDs. The index stays correct; stored links would not.
- **No incremental indexing.** Re-ingesting updates the files it sees; a file
  deleted from disk stays in SQLite until the database is reset. There is no
  delete endpoint.
- **Punctuation splits terms.** `TF-IDF` becomes `tf` and `idf`; there is no
  stemming, synonyms, or fuzzy matching.
- **Index in memory, one worker.** Memory grows linearly with the corpus, and each
  extra worker would build its own copy.
- **No auth, tenancy, rate limiting, or audit log.** Local single-user use only.
- **`/ask` is model-bound.** A 0.5B model is small: citations are reliable because
  they come from the retrieval step, but the prose can be terse and it sometimes
  repeats a placeholder instead of a chunk id.
- **Ingest reads any path the process can read.** Acceptable for a trusted local
  deployment, not for a shared one.

## What I would do next

1. **Incremental indexing:** track size and mtime per file, re-index only what
   changed, reconcile deletions with a delete endpoint.
2. **Tenant labels:** add a tenant column and filter search by the caller, which
   is the stretch goal closest to on-prem deployments.
3. **Better text handling:** light stemming, and a stopword decision made per
   query rather than globally.
4. **Scale out:** move postings to SQLite FTS5 or a sidecar index, keep the
   in-memory path for small corpora, and benchmark against BM25.
5. **Operations:** readiness separate from liveness, structured logs with request
   IDs, metrics.

## Repository layout

```text
docsearch_lite/            package
  api/                       FastAPI app, routes, schemas, error envelope
  adapters/sqlite.py         raw snapshot store
  adapters/ollama.py         loopback-only model client
  service.py                 use cases: ingest, search, document, ask
  tokenization.py            NFKC + casefold tokenizer
  chunking.py                word-window chunks with offsets
  tfidf.py                   in-memory ranking
  interfaces.py              store and LLM protocols
  models.py, ids.py, errors.py
tests/                     132 tests, one file per area
sample_data/                6 short documents, English and Indonesian
docs/evidence/              screenshots used by EVIDENCE.md
Dockerfile                  runtime and test stages
docker-compose.yml          one-command stack plus a test profile
docker-compose.llm.yml      optional Ollama override
ARCHITECTURE.md             components, request flows, invariants
EVIDENCE.md                 test run and real request/response captures
AI_USAGE.md                 AI tool disclosure
```

## AI usage

See [`AI_USAGE.md`](AI_USAGE.md) for the tools used, what was rejected or
corrected, and which decisions were made without generated code.
