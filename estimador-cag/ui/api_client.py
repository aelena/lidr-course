"""HTTP client of the estimator API, for the form interface.

The interface never talks to the LLM: every call goes through the API, so
whatever the API adds (provider fallback, cache, cost tracking) applies to the
form too. This module knows the API only through HTTP; it imports nothing
from `app`.
"""

import json
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import httpx

# 127.0.0.1, not localhost: on Windows localhost tries IPv6 first and costs ~2 s per connection.
DEFAULT_BASE_URL = "http://127.0.0.1:8000"

CONTEXT_PATH = "/api/v1/context"
USAGE_PATH = "/api/v1/usage"
SESSIONS_PATH = "/api/v1/sessions"

# The contract of a message, as the API defines it (`app/schemas/estimation.py`):
# the values travel in the form data; the labels are what the page shows.
PROJECT_TYPES = {
    "web_saas": "Producto web (SaaS)",
    "mobile_app": "App móvil",
    "internal_tool": "Herramienta interna",
    "data_pipeline": "Pipeline de datos",
}
DETAIL_LEVELS = {"summary": "Resumen", "medium": "Medio", "detailed": "Detallado"}
OUTPUT_FORMATS = {
    "phases_table": "Tabla de fases",
    "line_items": "Lista de partidas",
    "narrative": "Texto narrativo",
}
TRANSCRIPT_LENGTH = (3, 20_000)
ATTACHMENT_TYPES = ["pdf", "docx"]
ATTACHMENT_MB = 10  # the default of MAX_ATTACHMENT_MB; the API has the last word

# A file to attach: its name and its content.
Attachment = tuple[str, bytes]


class ApiError(Exception):
    """The API could not be reached or reported a problem; the message is for the user.

    `status` is that of the problem; None when there was no answer.
    """

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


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
    raise ApiError(describe_problem(problem), response.status_code)


def _call(client: httpx.Client, method: str, path: str, **params: str) -> dict[str, Any]:
    try:
        response = client.request(method, path, params=params)
    except httpx.HTTPError as error:
        raise _unreachable(client, error) from error
    _raise_for_problem(response)
    return response.json()


def fetch_context(client: httpx.Client, **choices: str) -> dict[str, Any]:
    """The system message, its examples and the model of a request with these choices.

    Without choices, those of the API's default request. `prompt_version` is one more,
    and `session_id` makes it the system message of the next turn of a conversation.
    """
    return _call(client, "GET", CONTEXT_PATH, **choices)


def fetch_usage(client: httpx.Client) -> dict[str, Any]:
    """What the API has spent today (UTC) and its daily budget, if it has one."""
    return _call(client, "GET", USAGE_PATH)


def create_session(client: httpx.Client) -> str:
    """Start a conversation and return its identifier."""
    return _call(client, "POST", SESSIONS_PATH)["session_id"]


def fetch_session(client: httpx.Client, session_id: str) -> dict[str, Any]:
    """What the API remembers of a conversation. A 404 `ApiError` if it no longer does."""
    return _call(client, "GET", f"{SESSIONS_PATH}/{session_id}")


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
    """The estimation of one message of a conversation, as the API streams it.

    `on_progress` gets how far the model is (`attempt`, `phases`) until the text
    arrives. Once iterated to the end, `result` holds the estimation as data, the
    metrics of the call and the conversation after it. Nothing is sent until
    iteration starts.
    """

    def __init__(
        self,
        client: httpx.Client,
        session_id: str,
        transcript: str,
        files: Sequence[Attachment] = (),
        on_progress: Callable[[dict[str, int]], None] = lambda progress: None,
        prompt_version: str | None = None,
        **choices: str,
    ) -> None:
        self._client, self._on_progress = client, on_progress
        self._path = f"{SESSIONS_PATH}/{session_id}/estimate/stream"
        self._data = {"transcript": transcript, **choices}
        self._files = [("attachments", file) for file in files]
        # None leaves the choice to the API: its default version.
        self._params = {"prompt_version": prompt_version} if prompt_version else {}
        self.result: dict[str, Any] | None = None

    def __iter__(self) -> Iterator[str]:
        try:
            with self._client.stream(
                "POST",
                self._path,
                data=self._data,
                files=self._files or None,
                params=self._params,
                headers={"Accept": "text/event-stream"},
            ) as response:
                _raise_for_problem(response)
                for event, data in _sse_events(response.iter_lines()):
                    if event == "token":
                        yield data
                    elif event == "progress":
                        self._on_progress(data)
                    elif event == "done":
                        self.result = data
                    elif event == "error":
                        raise ApiError(describe_problem(data), data.get("status"))
        except httpx.HTTPError as error:
            raise _unreachable(self._client, error) from error
        if self.result is None:
            raise ApiError("La API cortó la respuesta antes de terminar la estimación.")
