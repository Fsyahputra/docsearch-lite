"""End-to-end tests over HTTP with the real app and lifespan."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from docsearch_lite.adapters.sqlite import SQLiteIndexStore
from docsearch_lite.api.app import create_app
from docsearch_lite.tfidf import Tfidf
from docsearch_lite.service import SearchService

from tests.support import (
    MANIFEST,
    SAMPLE_DATA,
    SpyStore,
    assert_error,
    make_settings,
    write_text_file,
)


def _ingest_sample(client) -> dict:
    response = client.post("/ingest", json={"path": str(SAMPLE_DATA)})
    assert response.status_code == 200, response.text
    return response.json()


def test_ingest_sample_data_and_health(ingested_client) -> None:
    health = ingested_client.get("/health")
    assert health.status_code == 200, health.text
    body = health.json()
    assert body["status"] == "ok"
    assert body["index"]["documents"] == 6
    assert body["index"]["chunks"] == 6
    assert body["index"]["terms"] > 0


@pytest.mark.parametrize(
    "entry",
    MANIFEST,
    ids=[entry["expected_file"] for entry in MANIFEST],
)
def test_manifest_queries_rank_expected_file(ingested_client, entry) -> None:
    response = ingested_client.get(
        "/search", params={"q": entry["suggested_query"], "k": 5}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["query"] == entry["suggested_query"]
    assert body["k"] == 5
    assert body["results"], body
    assert body["results"][0]["file_name"] == entry["expected_file"]
    for hit in body["results"]:
        assert set(hit) == {
            "chunk_id",
            "document_id",
            "file_name",
            "snippet",
            "score",
            "start_char",
            "end_char",
        }
        assert isinstance(hit["score"], (int, float))
        assert hit["snippet"]
        assert hit["start_char"] >= 0
        assert hit["end_char"] >= hit["start_char"]

    document = ingested_client.get(f"/documents/{body['results'][0]['document_id']}")
    assert document.status_code == 200, document.text
    assert entry["path"].endswith(document.json()["source_path"])


def test_search_offsets_snippet_and_document_detail(ingested_client) -> None:
    search = ingested_client.get("/search", params={"q": "offline search"})
    assert search.status_code == 200, search.text
    hit = search.json()["results"][0]

    document_response = ingested_client.get(
        f"/documents/{hit['document_id']}"
    )
    assert document_response.status_code == 200, document_response.text
    document = document_response.json()
    assert set(document) == {
        "document_id",
        "file_name",
        "source_path",
        "text",
        "chunks",
    }
    assert document["document_id"] == hit["document_id"]
    assert document["file_name"] == hit["file_name"]
    assert document["text"][hit["start_char"] : hit["end_char"]] == hit["snippet"]

    matching_chunks = [
        chunk
        for chunk in document["chunks"]
        if chunk["chunk_id"] == hit["chunk_id"]
    ]
    assert len(matching_chunks) == 1
    chunk = matching_chunks[0]
    assert chunk["text"] == hit["snippet"]
    assert chunk["start_char"] == hit["start_char"]
    assert chunk["end_char"] == hit["end_char"]
    assert hit["chunk_id"] == f"{hit['document_id']}:{chunk['ordinal']}"
    assert [item["ordinal"] for item in document["chunks"]] == sorted(
        item["ordinal"] for item in document["chunks"]
    )


def test_search_echoes_original_query_and_respects_k(ingested_client) -> None:
    response = ingested_client.get(
        "/search", params={"q": "  offline search  ", "k": 1}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["query"] == "  offline search  "
    assert body["k"] == 1
    assert len(body["results"]) == 1


def test_get_unknown_document_uses_error_envelope(client) -> None:
    response = client.get("/documents/does-not-exist")

    error = assert_error(response, 404, "document_not_found")
    assert error["details"].get("document_id") == "does-not-exist"


def test_search_without_hits_returns_empty_results(ingested_client) -> None:
    response = ingested_client.get("/search", params={"q": "zzzznotfound"})

    assert response.status_code == 200, response.text
    assert response.json()["results"] == []


@pytest.mark.parametrize(
    ("params", "status_code", "code"),
    [
        ({}, 422, "validation_error"),
        ({"q": ""}, 400, "empty_query"),
        ({"q": "   "}, 400, "empty_query"),
        ({"q": "!!!"}, 400, "empty_query"),
        ({"q": "alpha", "k": 0}, 400, "invalid_k"),
        ({"q": "alpha", "k": 51}, 400, "invalid_k"),
        ({"q": "alpha", "k": "not-an-int"}, 422, "validation_error"),
        ({"q": "", "k": 0}, 400, "empty_query"),
    ],
)
def test_search_validation_envelopes(
    client, params: dict, status_code: int, code: str
) -> None:
    response = client.get("/search", params=params)

    error = assert_error(response, status_code, code)
    if code == "validation_error":
        assert isinstance(error["details"].get("errors"), list)


def test_ingest_body_validation_and_path_errors(client, tmp_path) -> None:
    existing_file = write_text_file(tmp_path / "a.txt", "hello")
    missing = tmp_path / "missing-folder"

    cases = [
        ({}, 422, "validation_error"),
        ({"path": ""}, 400, "invalid_ingest_path"),
        ({"path": "   "}, 400, "invalid_ingest_path"),
        ({"path": str(missing)}, 404, "ingest_path_not_found"),
        ({"path": str(existing_file)}, 400, "invalid_ingest_path"),
        ({"path": str(tmp_path), "extra": 1}, 422, "validation_error"),
        ({"path": None}, 422, "validation_error"),
    ]
    for payload, status_code, code in cases:
        response = client.post("/ingest", json=payload)
        assert_error(response, status_code, code)


def test_unknown_route_uses_http_error_envelope(client) -> None:
    response = client.get("/route-that-does-not-exist")
    assert_error(response, 404, "http_error")


def test_lifespan_rebuilds_index_after_restart(tmp_path) -> None:
    settings = make_settings(tmp_path)
    with TestClient(create_app(settings)) as first:
        assert first.get("/health").json()["index"] == {
            "documents": 0,
            "chunks": 0,
            "terms": 0,
        }
        _ingest_sample(first)
        assert first.get("/health").json()["index"]["documents"] == 6

    with TestClient(create_app(settings)) as second:
        health = second.get("/health")
        assert health.status_code == 200
        assert health.json()["index"]["documents"] == 6
        assert health.json()["index"]["chunks"] == 6
        search = second.get("/search", params={"q": "pencarian arsip"})
        assert search.status_code == 200, search.text
        assert search.json()["results"][0]["file_name"] == "pencarian_arsip.txt"


def test_search_and_health_do_not_touch_the_store(tmp_path) -> None:
    settings = make_settings(tmp_path)
    real_store = SQLiteIndexStore(settings.db_path)
    spy_store = SpyStore(real_store)
    service = SearchService(
        settings=settings,
        store=spy_store,
        index=Tfidf(),
    )
    app = create_app(settings, service)
    with TestClient(app) as client:
        _ingest_sample(client)
        spy_store.calls.clear()

        search = client.get("/search", params={"q": "offline search"})
        assert search.status_code == 200, search.text
        assert spy_store.calls == []

        health = client.get("/health")
        assert health.status_code == 200, health.text
        assert spy_store.calls == []
