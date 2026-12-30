"""HTTP client of the estimator API, for the form interface.

The interface never talks to the LLM: every call goes through the API, so
whatever the API adds (provider fallback, cache, cost tracking) applies to the
form too. This module knows the API only through HTTP; it imports nothing
from `app`.
"""

import json
from collections.abc import Callable, Iterator
from typing import Any

import httpx

# 127.0.0.1, not localhost: on Windows localhost tries IPv6 first and costs ~2 s per connection.
DEFAULT_BASE_URL = "http://127.0.0.1:8000"

CONTEXT_PATH = "/api/v1/context"
USAGE_PATH = "/api/v1/usage"
STREAM_PATH = "/api/v1/estimate/stream"

# The contract of a request, as the API defines it (`app/schemas/estimation.py`):
# the values travel in the JSON; the labels are what the form shows.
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
DESCRIPTION_LENGTH = (20, 2000)

EstimationRequest = dict[str, str]


def estimation_request(
    description: str, project_type: str, detail_level: str, output_format: str
) -> EstimationRequest:
    """The body of a request, from what the form holds."""
    return {
        "description": description.strip(),
        "project_type": project_type,
        "detail_level": detail_level,
        "output_format": output_format,
    }


def choices_of(request: EstimationRequest) -> dict[str, str]:
    """The three choices of a request: all that the system message depends on."""
    return {key: value for key, value in request.items() if key != "description"}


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


def _get(client: httpx.Client, path: str, **params: str) -> dict[str, Any]:
    try:
        response = client.get(path, params=params)
    except httpx.HTTPError as error:
        raise _unreachable(client, error) from error
    _raise_for_problem(response)
    return response.json()


def fetch_context(client: httpx.Client, **choices: str) -> dict[str, Any]:
    """The system message, its examples and the model of a request with these choices.

    Without choices, those of the API's default request. `prompt_version` is one more.
    """
    return _get(client, CONTEXT_PATH, **choices)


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

    `on_progress` gets how far the model is (`attempt`, `phases`) until the text
    arrives. Once iterated to the end, `result` holds the estimation as data and
    the metrics of the call. Nothing is sent until iteration starts.
    """

    def __init__(
        self,
        client: httpx.Client,
        request: EstimationRequest,
        prompt_version: str | None = None,
        on_progress: Callable[[dict[str, int]], None] = lambda progress: None,
    ) -> None:
        self._client, self._body, self._on_progress = client, request, on_progress
        # None leaves the choice to the API: its default version.
        self._params = {"prompt_version": prompt_version} if prompt_version else {}
        self.result: dict[str, Any] | None = None

    def __iter__(self) -> Iterator[str]:
        try:
            with self._client.stream(
                "POST",
                STREAM_PATH,
                json=self._body,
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
                        raise ApiError(describe_problem(data))
        except httpx.HTTPError as error:
            raise _unreachable(self._client, error) from error
        if self.result is None:
            raise ApiError("La API cortó la respuesta antes de terminar la estimación.")
