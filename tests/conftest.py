"""Shared pytest fixtures for canonical DocSearch Lite tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from docsearch_lite.api.app import create_app

from tests.support import SAMPLE_DATA, make_settings


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def client(settings):
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def ingested_client(client):
    response = client.post("/ingest", json={"path": str(SAMPLE_DATA)})
    assert response.status_code == 200, response.text
    return client
