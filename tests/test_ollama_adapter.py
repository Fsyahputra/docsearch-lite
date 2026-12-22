"""Tests for the local Ollama adapter against a loopback mock server."""

from __future__ import annotations

import contextlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from docsearch_lite.adapters.ollama import OllamaChatClient
from docsearch_lite.errors import LlmUnavailableError


class _MockOllamaHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length)
        try:
            body = json.loads(raw_body)
        except json.JSONDecodeError:
            body = None
        self.server.requests.append(
            {
                "path": self.path,
                "headers": dict(self.headers),
                "body": body,
            }
        )

        mode = self.server.mode
        if mode == "timeout":
            time.sleep(0.4)
            return

        if mode == "http500":
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            payload = b'{"error":"boom"}'
        elif mode == "invalid-json":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            payload = b"not-json"
        elif mode == "empty-content":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            payload = json.dumps({"message": {"content": ""}}).encode("utf-8")
        elif mode == "missing-content":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            payload = json.dumps({"message": {}}).encode("utf-8")
        else:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            payload = json.dumps({"message": {"content": "jawaban lokal"}}).encode(
                "utf-8"
            )

        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        with contextlib.suppress(OSError):
            self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        return


class _MockOllamaServer(ThreadingHTTPServer):
    daemon_threads = True


@pytest.fixture
def ollama_server():
    server = _MockOllamaServer(("127.0.0.1", 0), _MockOllamaHandler)
    server.mode = "ok"
    server.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _client(server, *, timeout_seconds: float = 2.0) -> OllamaChatClient:
    return OllamaChatClient(
        f"http://127.0.0.1:{server.server_port}",
        "qwen2.5:0.5b",
        timeout_seconds=timeout_seconds,
    )


def test_complete_posts_expected_local_chat_request(ollama_server) -> None:
    client = _client(ollama_server)

    answer = client.complete(system_prompt="SYS", user_prompt="USER")

    assert answer == "jawaban lokal"
    assert len(ollama_server.requests) == 1
    request = ollama_server.requests[0]
    assert request["path"] == "/api/chat"
    assert request["headers"].get("Content-Type", "").startswith("application/json")
    body = request["body"]
    assert body["model"] == "qwen2.5:0.5b"
    assert body["stream"] is False
    assert isinstance(body["messages"], list)
    assert [message["role"] for message in body["messages"]] == ["system", "user"]
    assert body["messages"][0]["content"] == "SYS"
    assert body["messages"][1]["content"] == "USER"


@pytest.mark.parametrize(
    "mode",
    ["http500", "invalid-json", "empty-content", "missing-content"],
)
def test_complete_maps_bad_responses_to_unavailable(ollama_server, mode: str) -> None:
    ollama_server.mode = mode
    client = _client(ollama_server)

    with pytest.raises(LlmUnavailableError):
        client.complete(system_prompt="SYS", user_prompt="USER")


def test_complete_maps_timeout_to_unavailable(ollama_server) -> None:
    ollama_server.mode = "timeout"
    client = _client(ollama_server, timeout_seconds=0.05)

    with pytest.raises(LlmUnavailableError):
        client.complete(system_prompt="SYS", user_prompt="USER")
