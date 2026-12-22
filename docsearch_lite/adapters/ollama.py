"""Local Ollama adapter for the optional ``/ask`` endpoint."""

from __future__ import annotations

import http.client
import json
from urllib import error, request
from urllib.parse import urlsplit

from ..errors import LlmUnavailableError

_ALLOWED_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1"})


class _NoRedirectHandler(request.HTTPRedirectHandler):
    """Prevent a local endpoint from redirecting the client to another host."""

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


# Do not use environment proxies: requests must go directly to loopback.
_OPENER = request.build_opener(request.ProxyHandler({}), _NoRedirectHandler())


def _validate_base_url(base_url: str) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty local HTTP URL")

    candidate = base_url.strip()
    try:
        parsed = urlsplit(candidate)
        hostname = parsed.hostname
    except ValueError as exc:
        raise ValueError(f"base_url is invalid: {exc}") from exc

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(
            "base_url has an invalid port; expected an integer between 1 and 65535"
        ) from exc

    if parsed.scheme != "http" or hostname not in _ALLOWED_HOSTNAMES:
        raise ValueError(
            "base_url must use http and hostname localhost, 127.0.0.1, or ::1"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base_url must not contain credentials")
    if parsed.query or parsed.fragment or "?" in candidate or "#" in candidate:
        raise ValueError("base_url must not contain a query or fragment")
    if parsed.netloc.endswith(":") or (
        port is not None and not 1 <= port <= 65535
    ):
        raise ValueError("base_url port must be an integer between 1 and 65535")

    return candidate.rstrip("/")


class OllamaChatClient:
    """HTTP client for a local Ollama instance using only the stdlib."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._base_url = _validate_base_url(base_url)
        self._model = model
        self._timeout_seconds = timeout_seconds

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def model(self) -> str:
        return self._model

    def complete(self, *, system_prompt: str, user_prompt: str) -> str:
        """POST to ``{base_url}/api/chat`` with ``stream: false``."""
        body = json.dumps(
            {
                "model": self._model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        http_request = request.Request(
            f"{self._base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with _OPENER.open(
                http_request, timeout=self._timeout_seconds
            ) as response:
                status = response.getcode()
                if not isinstance(status, int) or not 200 <= status < 300:
                    raise LlmUnavailableError(
                        f"Local Ollama returned HTTP {status}."
                    )
                raw_body = response.read()
        except LlmUnavailableError:
            raise
        except error.HTTPError as exc:
            raise LlmUnavailableError(
                f"Local Ollama returned HTTP {exc.code}."
            ) from exc
        except (
            error.URLError,
            TimeoutError,
            OSError,
            http.client.HTTPException,
        ) as exc:
            detail = str(exc) or exc.__class__.__name__
            raise LlmUnavailableError(
                f"Local Ollama request failed: {detail}"
            ) from exc

        try:
            decoded_body = raw_body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise LlmUnavailableError(
                "Local Ollama response is not valid UTF-8."
            ) from exc

        try:
            response_data = json.loads(decoded_body)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise LlmUnavailableError(
                "Local Ollama response is not valid JSON."
            ) from exc

        if not isinstance(response_data, dict):
            raise LlmUnavailableError(
                "Local Ollama response must be a JSON object."
            )
        message = response_data.get("message")
        if not isinstance(message, dict):
            raise LlmUnavailableError(
                "Local Ollama response is missing a valid message object."
            )
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LlmUnavailableError(
                "Local Ollama response message.content must be a non-empty string."
            )
        return content
