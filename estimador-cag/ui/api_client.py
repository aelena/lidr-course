"""Cliente HTTP de la API del estimador, para la interfaz del formulario.

La interfaz nunca habla con el LLM: todas las llamadas pasan por la API, así que
lo que la API añade (proveedor de respaldo, cache, control del coste) vale también
para el formulario. Este módulo solo conoce la API por HTTP; no importa nada de
`app`.
"""

import json
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import httpx

# 127.0.0.1 y no localhost: en Windows localhost prueba antes IPv6 y cuesta ~2 s por conexión.
DEFAULT_BASE_URL = "http://127.0.0.1:8000"

CONTEXT_PATH = "/api/v1/context"
USAGE_PATH = "/api/v1/usage"
SESSIONS_PATH = "/api/v1/sessions"

# El contrato de un mensaje, como lo define la API (`app/schemas/estimation.py`):
# los valores viajan en los datos del formulario; las etiquetas son lo que enseña la página.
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
# La primera opción es no pedir ninguna: la API la deduce de la conversación.
TIERS = {
    "": "Automática",
    "executive": "Dirección",
    "pm": "Gestión del proyecto",
    "developer": "Equipo técnico",
    "default": "General",
}
TRANSCRIPT_LENGTH = (3, 20_000)
ATTACHMENT_TYPES = ["pdf", "docx"]
ATTACHMENT_MB = 10  # el valor por defecto de MAX_ATTACHMENT_MB; la última palabra es de la API

# Un archivo que adjuntar: su nombre y su contenido.
Attachment = tuple[str, bytes]


class ApiError(Exception):
    """No se pudo llegar a la API o esta informó de un problema; el mensaje es para el usuario.

    `status` es el del problema; `None` cuando no hubo respuesta.
    """

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def http_client(base_url: str = DEFAULT_BASE_URL) -> httpx.Client:
    # Una estimación tarda varios segundos, pero un servidor caído debe fallar enseguida.
    return httpx.Client(base_url=base_url, timeout=httpx.Timeout(120.0, connect=5.0))


def describe_problem(problem: dict[str, Any]) -> str:
    """Una línea a partir de un objeto Problem Details (RFC 9457)."""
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
    """El system prompt, sus ejemplos y el modelo de una petición con estas opciones.

    Sin opciones, los de la petición por defecto de la API. `prompt_version` es una más,
    y con `session_id` es el system prompt del próximo turno de una conversación.
    """
    return _call(client, "GET", CONTEXT_PATH, **choices)


def fetch_usage(client: httpx.Client) -> dict[str, Any]:
    """Lo que la API ha gastado hoy (UTC) y su presupuesto diario, si lo tiene."""
    return _call(client, "GET", USAGE_PATH)


def create_session(client: httpx.Client) -> str:
    """Empezar una conversación y devolver su identificador."""
    return _call(client, "POST", SESSIONS_PATH)["session_id"]


def fetch_session(client: httpx.Client, session_id: str) -> dict[str, Any]:
    """Lo que la API recuerda de una conversación. Un `ApiError` 404 si ya no la recuerda."""
    return _call(client, "GET", f"{SESSIONS_PATH}/{session_id}")


def _sse_events(lines: Iterator[str]) -> Iterator[tuple[str, Any]]:
    """Entregar (evento, datos JSON ya decodificados) por cada Server-Sent Event."""
    event, data = "message", []
    for line in lines:
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line and data:  # una línea en blanco termina el evento
            yield event, json.loads("\n".join(data))
            event, data = "message", []


class EstimationStream:
    """La estimación de un mensaje de una conversación, en streaming desde la API.

    `on_progress` recibe por dónde va el modelo (`attempt`, `phases`, o `round` al revisar) hasta que llega
    el texto. Una vez iterado hasta el final, `result` tiene la estimación como datos,
    las métricas de la llamada y la conversación después de ella. No se envía nada
    hasta que empieza la iteración.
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
        # Una opción vacía no viaja: es dejar que decida la API.
        self._data = {"transcript": transcript, **{k: v for k, v in choices.items() if v}}
        self._files = [("attachments", file) for file in files]
        # None deja la elección a la API: su versión por defecto.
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
                    elif event in ("progress", "review"):
                        self._on_progress(data)
                    elif event == "done":
                        self.result = data
                    elif event == "error":
                        raise ApiError(describe_problem(data), data.get("status"))
        except httpx.HTTPError as error:
            raise _unreachable(self._client, error) from error
        if self.result is None:
            raise ApiError("La API cortó la respuesta antes de terminar la estimación.")
