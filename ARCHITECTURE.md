# Architecture

DocSearch Lite is a single-process, offline search service. This document covers
the components, how a request moves through them, and why the boundaries sit
where they do. Request and response shapes are in [`README.md`](README.md), and
the behaviour itself is in [`EVIDENCE.md`](EVIDENCE.md) and `tests/`.

## Shape of the system

```text
   client
     │  HTTP/JSON
     ▼
   api/                     routes, schemas, error envelope, app factory
     │
     ▼
   service.SearchService    validation, use cases, ordering
     │
     ├── tokenization ─ chunking ─ tfidf        pure text work, no I/O
     ├── interfaces.IndexStore ──► adapters/sqlite    raw snapshot
     ├── interfaces.LlmClient  ──► adapters/ollama    loopback HTTP
     └── config.Settings                        environment, validated once
```

Two rules hold the shape together:

1. **The HTTP layer owns no rules.** It parses JSON, maps domain objects to
   responses, and picks status codes. Anything that decides *what* happens lives
   in `SearchService`.
2. **The text modules own no I/O.** `tokenization`, `chunking`, and `tfidf` are
   plain Python: no FastAPI, no SQLite, no HTTP, no files. They are the part a
   reviewer can read and reason about on their own.

## Components

| Component | Responsibility | May depend on |
|---|---|---|
| `api/` | Routes, Pydantic schemas, error envelope, app factory, lifespan | service, models, errors |
| `service.SearchService` | Validation, ingest orchestration, rebuild, search, ask, document lookup | text modules, interfaces, config, models, errors |
| `tokenization`, `chunking`, `tfidf` | Normalisation, chunk windows, ranking | models only |
| `interfaces` | `IndexStore` and `LlmClient` protocols | models |
| `adapters/sqlite` | Schema, transaction, snapshot load, document reads | interfaces, models, `sqlite3` |
| `adapters/ollama` | Chat request to a loopback Ollama, failure mapping | interfaces, stdlib HTTP |
| `config.Settings` | Environment parsing and validation, fails at startup | stdlib |
| `ids`, `models`, `errors` | Document and chunk identity, frozen data types, error codes | stdlib |

The two things most likely to change are ranking and storage. Ranking sits behind
a plain class, storage sits behind a protocol, and the service is the only place
that knows both exist. That is also what keeps the suite cheap: most tests run
the text modules without HTTP, and the API tests use the real stack only where
the wiring is what is being tested.

## How a request moves

### Startup

`lifespan` calls `service.initialize()` before the first request: create the
SQLite file and tables if they are missing, load the full raw snapshot, and fit
the in-memory TF-IDF index. The process is ready only after the fit completes;
there is no lazy initialisation per request.

### Ingest

1. Scan the root recursively in deterministic path order. Hidden entries and
   symlinks are skipped; only `.txt`, `.md`, and `.markdown` regular files are
   candidates.
2. Validate and read every candidate: stat, size limit, UTF-8 decode, non-empty
   content. A single bad file aborts the request before any write.
3. Split each document into word windows with character offsets, and count raw
   terms per chunk.
4. Upsert every document in one SQLite transaction (old chunks cascade away, new
   rows are inserted). The commit is the point of no return.
5. After the commit, reload the snapshot and rebuild the whole in-memory index.

The order is the design: validation before writes, commit before rebuild. A
rebuild failure cannot corrupt storage, and a failed ingest cannot leave a
half-indexed batch behind.

### Search

Validate the query (it has to produce at least one token) and `k`, tokenise the
query with the same function used at index time, score every candidate chunk by
cosine similarity, drop zero scores, sort by score then `chunk_id`, and take the
top `k`. Search reads the in-memory index only: it never touches SQLite and never
calls the model.

### Document detail

A direct store read returning metadata, full text, and chunks ordered by ordinal.
The `start_char`/`end_char` pair slices the document text exactly, so a client can
reconstruct any snippet from the document alone.

### Ask (optional)

Validate the question, then check that the LLM is enabled and that a client
exists. Retrieve top-k chunks through the normal search path; if nothing
matches, return a fixed answer without calling the model. Otherwise build a
prompt from the snippets and their `chunk_id`s, call the local Ollama endpoint,
and return the answer with a `citations` array built from the retrieved chunks,
not from whatever the model wrote inline. A model failure becomes `503`; it never
degrades the core endpoints.

## Data model

Three tables, all of them raw data:

```text
documents(document_id, file_name, source_path, text)
chunks(chunk_id, document_id, file_name, ordinal, text, start_char, end_char)
term_counts(chunk_id, term, count)
```

- `document_id = sha256(resolved absolute path)`, `chunk_id = document_id:ordinal`.
- Raw counts are stored, not TF-IDF weights. Weights depend on collection-wide
  statistics (`N`, `df`), so persisting them would make every ingest responsible
  for rewriting the whole index. Raw rows plus a rebuild are simpler to keep
  correct, and the fit is milliseconds at this size.
- Rebuild is always full. Incremental postings are the first thing to add when
  the corpus stops fitting comfortably.

## Decisions and what they cost

| Decision | Why | Cost accepted |
|---|---|---|
| Hand-written TF-IDF instead of a library | The task asks for ranking you can explain; forty auditable lines with exact-score tests beat a dependency | No BM25, no phrase queries, no field boosts |
| Sublinear TF, smoothed IDF, L2 cosine | Repeated terms stop dominating, common terms stay non-zero, scores are comparable across chunk lengths | Less intuitive than raw counts |
| NFKC + casefold, no stopwords, no stemming | One rule works for English and Indonesian; short queries keep every term they have | `tfidf` does not match `TF-IDF`; affixed forms are separate tokens |
| Word-window chunks in characters (800/100) | Offsets stay valid and boundaries never cut words | A fact can straddle a boundary; overlap duplicates some text |
| Vectors in memory, rebuilt from SQLite | Search is a dot product over RAM with no query-time I/O | Memory grows with the corpus; one worker per process |
| Ingest is atomic and fail-fast | The index either matches what was read or stays unchanged | One broken file blocks the batch, by design |
| Upsert by resolved path | Re-ingesting updates in place and keeps IDs stable for the same file | IDs are machine-local; a moved corpus looks like a new corpus |
| One error envelope with stable codes | Clients branch on `code`, not on prose or status alone | Every new failure needs a code |
| `/ask` behind a default-off flag, loopback only | The offline guarantee is structural, not a configuration promise | Enabling it needs a model already running locally |
| Deterministic ordering everywhere | Same corpus and query produce the same response bytes | Sorted work on every fit and query |

## Invariants

These are what the tests defend; breaking one is a bug, not a trade-off.

- Same input, same ranking: sorted term iteration, `chunk_id` tie-break, no
  randomness, timestamps, or filesystem-order dependence.
- Offsets are exact: `document.text[start:end] == chunk.text`.
- Ingest is all-or-nothing: no row is written unless every candidate file is
  valid.
- The index is never queried before it is fitted; it is rebuilt after every
  commit.
- Search and health never read SQLite; document detail never reads the index.
- The text modules import neither FastAPI, SQLite, nor HTTP.
- LLM URLs are loopback only, with no proxy and no redirects; there is no cloud
  fallback at runtime.

## Boundaries under failure

A storage failure at startup stops the process: serving an empty index over a
broken database would hide data loss. A rebuild failure after a successful commit
returns `500` and leaves the raw data intact for the next start. An unreachable,
slow, or malformed model response is contained in `/ask` as `503`. Oversized or
undecodable files are rejected before their content is indexed. The full list is
in the README's failure table, because these paths are product behaviour as much
as the happy ones.

## Where it grows

1. Incremental indexing: track size and mtime, re-index only changed files,
   reconcile deletions. It needs a decision about explicit delete endpoints.
2. Postings on disk (SQLite FTS5) once the corpus no longer fits in memory, with a
   benchmark against BM25 at the same time.
3. Tenant labels on documents plus a search filter, which is the stretch goal
   closest to on-prem deployments.
4. Structured logs with request IDs, and separate readiness from liveness, before
   any multi-worker deployment. The single-writer assumption is deliberate for
   now.
