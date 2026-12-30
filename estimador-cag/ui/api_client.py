"""HTTP client of the estimator API, for the chat interface.

The interface never talks to the LLM: every call goes through the API, so
whatever the API adds (provider fallback, cache, cost tracking) applies to the
chat too. This module knows the API only through HTTP; it imports nothing
from `app`.
"""

import json
from collections.abc import Iterator
from typing import Any

import httpx

# 127.0.0.1, not localhost: on Windows localhost tries IPv6 first and costs ~2 s per connection.
DEFAULT_BASE_URL = "http://127.0.0.1:8000"

CONTEXT_PATH = "/api/v1/context"
USAGE_PATH = "/api/v1/usage"
STREAM_PATH = "/api/v1/estimate/stream"

Message = dict[str, str]


class ApiError(Exception):
    """The API could not be reached or reported a problem; the message is for the user."""


def http_client(base_url: str = DEFAULT_BASE_URL) -> httpx.Client:
    # An estimation takes several seconds, but a server that is down should fail fast.
    return httpx.Client(base_url=base_url, timeout=httpx.Timeout(120.0, connect=5.0))


def describe_problem(problem: dict[str, Any]) -> str:
    """One line from a Problem Details object (RFC 9457)."""
    fields = "; ".join(
        f"{error.get('pointer', '')}: {error.get('detail', '')}"
        for error in problem.get("errors", [])
    )
    parts = (problem.get("title", "Error"), fields or problem.get("detail"))
    return ": ".join(part for part in parts if part)


def _unreachable(client: httpx.Client, error: httpx.HTTPError) -> ApiError:
    return ApiError(
        f"No se pudo conectar con la API en {client.base_url} ({type(error).__name__}). "
        "¿Está arrancada? `uv run uvicorn app.main:app`"
    )


def _raise_for_problem(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        problem = json.loads(response.read())
    except ValueError:
        problem = {"title": f"HTTP {response.status_code}"}
    raise ApiError(describe_problem(problem))


def _get(client: httpx.Client, path: str) -> dict[str, Any]:
    try:
        response = client.get(path)
    except httpx.HTTPError as error:
        raise _unreachable(client, error) from error
    _raise_for_problem(response)
    return response.json()


def fetch_context(client: httpx.Client) -> dict[str, Any]:
    """The system prompt, the injected examples and the model of a default request."""
    return _get(client, CONTEXT_PATH)


def fetch_usage(client: httpx.Client) -> dict[str, Any]:
    """What the API has spent today (UTC) and its daily budget, if it has one."""
    return _get(client, USAGE_PATH)


def _sse_events(lines: Iterator[str]) -> Iterator[tuple[str, Any]]:
    """Yield (event, decoded JSON data) for each Server-Sent Event."""
    event, data = "message", []
    for line in lines:
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line and data:  # a blank line ends the event
            yield event, json.loads("\n".join(data))
            event, data = "message", []


class EstimationStream:
    """The text of an estimation as the API streams it.

    Once iterated to the end, `result` holds the metrics of the call
    (model, tokens, times). Nothing is sent until iteration starts.
    """

    def __init__(self, client: httpx.Client, transcription: str, history: list[Message]) -> None:
        self._client = client
        self._body = {"transcription": transcription, "history": history}
        self.result: dict[str, Any] | None = None

    def __iter__(self) -> Iterator[str]:
        try:
            with self._client.stream(
                "POST", STREAM_PATH, json=self._body, headers={"Accept": "text/event-stream"}
            ) as response:
                _raise_for_problem(response)
                for event, data in _sse_events(response.iter_lines()):
                    if event == "token":
                        yield data
                    elif event == "done":
                        self.result = data
                    elif event == "error":
                        raise ApiError(describe_problem(data))
        except httpx.HTTPError as error:
            raise _unreachable(self._client, error) from error
        if self.result is None:
            raise ApiError("La API cortó la respuesta antes de terminar la estimación.")
