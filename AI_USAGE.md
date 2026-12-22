# AI usage

This file discloses how AI tools were used for DocSearch Lite, as asked in
Section 5 of the assignment.

## Tools used, and for what

| Tool | Used for |
|---|---|
| OpenCode (coding agent) running `deepseek-v4-1-flash-1017` behind a local Mistral Vibe gateway | Implementation drafts, test scaffolding, Docker packaging, documentation drafts, and running the verification commands |
| A second agent pass with `mistral-5-flash` | Cropping the Swagger screenshots used in `EVIDENCE.md`; I checked each result by eye |
| Local Ollama `qwen2.5:0.5b` | The runtime model behind the optional `/ask` endpoint, not a development tool |

The core service makes no network calls at all. `/ask` only talks to a loopback
Ollama instance, and it is off unless `DOCSEARCH_LLM_ENABLED=true`.

## How the work was done

I decided the scope and the design first, then built it in small commits, each one
green:

1. tokenisation, chunking, and TF-IDF as separate steps with their own tests;
2. settings from the environment, then folder ingest;
3. the HTTP layer and its end-to-end tests;
4. SQLite persistence, then `/ask`, then Docker and CI, then a ruff pass.

For each commit the loop was: read the diff, run `pytest -q` plus
`python -m compileall`, then run the thing (`curl`, Swagger UI, or the Docker
stack) and compare what came back with what the code claims. Nothing was accepted
because it looked reasonable; the endpoint had to answer.

## Examples where AI output was rejected or corrected

**1. A Docker port collision.** The first compose file published `8000:8000`,
which is already taken on this machine, so the container failed to start. The
published port is now `DOCSEARCH_HTTP_PORT` with a default of 8000. This was
caught by starting the stack, not by reading the file.

**2. `host.docker.internal` was rejected for `/ask`.** The first idea for reaching
host Ollama from the container needed that hostname, which would have meant
relaxing the rule that LLM URLs are loopback only. The override file joins the
host network namespace instead, so the address inside the container stays
`127.0.0.1:11434` and the rule holds.

**3. An evaluation stretch goal was dropped.** A small MRR script was drafted and
scored 1.000 against `sample_data`. That number is meaningless: six documents
whose queries quote their own titles cannot show retrieval quality. I removed it
and kept persistence, `/ask`, and CI, which are the stretch goals I can defend.

**4. The test suite was trimmed from 174 to 131 cases.** The first pass had
duplicate parametrisations of the same rule and service-level tests that repeated
what the HTTP test already proved end to end. I kept the ones that pin a
different guarantee (for example the chunk overlap test, which asserts the
semantic promise rather than just the offsets) and merged the rest into the API
tests. One concurrency regression test was added later, so the suite is 132
cases and runs in about 3.5 s.

**5. Wrong error code in the evidence draft.** I wrote that a disabled `/ask`
returns `llm_unavailable`. Calling the endpoint showed `llm_disabled`, so the
document was corrected to match the service. Small, but it is the kind of thing
that is only visible when the request is actually made.

## What I decided

- Scope: core requirements, plus persistence, a default-off `/ask`, and CI. No
  evaluation, no access control, no incremental indexing.
- Ranking: hand-written TF-IDF with sublinear term frequency and cosine
  similarity, so the scoring is explainable line by line.
- Text handling: NFKC plus casefold and a Unicode word pattern, no stopword list
  and no stemming, because one rule has to serve both languages.
- Chunking: word windows of 800 characters with 100 characters of overlap, so
  boundaries never cut a word and offsets stay valid.
- Storage: SQLite keeps raw documents, chunks, and term counts; the TF-IDF index
  is rebuilt in memory at startup. Weights are derived data, so storing them
  would only create a second thing to keep consistent.
- Errors: one envelope with stable codes, because clients should branch on
  `code`, not on prose.
- Naming and layout: `SearchService`, `Tfidf`, `split_chunks`, `service.py`,
  `interfaces.py`, `models.py`. The first drafts had longer names from the agent
  (`DocSearchService`, `TfidfIndex`, `usecases.py`, `ports.py`); I renamed them to
  what I would actually write.
- The commit sequence, branch name, and what belongs in each commit.

## What the agent drafted, and how I verified it

The implementation modules (`tokenization`, `chunking`, `tfidf`, `service`, the
SQLite and Ollama adapters, the API layer), the Docker packaging, and the first
drafts of the README, `ARCHITECTURE.md`, and this file were produced with the
agent, then read and run by me. Every test in the suite executes in CI, and I can
explain any of them in the interview, including the ones I chose to keep when
trimming.

I own the submitted code. If a line cannot be explained in the technical
interview, it should not be in the submission.
