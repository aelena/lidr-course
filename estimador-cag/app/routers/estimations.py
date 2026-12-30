from collections.abc import Callable, Iterator
from dataclasses import asdict
from enum import StrEnum

import structlog
from fastapi import APIRouter, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.config import get_settings
from app.problems import PROBLEM_RESPONSES, SERVICE_PROBLEMS
from app.prompts.loader import (
    DEFAULT_VERSION,
    load_examples,
    prompt_versions,
    render_estimation_prompt,
)
from app.schemas.estimation import (
    DetailLevel,
    EstimationRequest,
    EstimationResponse,
    OutputFormat,
    ProjectType,
    PromptContext,
    StreamSummary,
    Usage,
)
from app.services import budget
from app.services.llm_service import (
    EstimationStream,
    Progress,
    Reviewing,
    generate_estimation,
    stream_estimation,
)
from app.sessions import sessions

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"], responses=PROBLEM_RESPONSES)

# Las versiones que hay en disco al arrancar la API: una de ellas, o un 422.
PromptVersion = StrEnum("PromptVersion", {version: version for version in prompt_versions()})
DEFAULT_PROMPT = PromptVersion(DEFAULT_VERSION)


def sse_events(
    start: Callable[[], EstimationStream], path: str, summary: type[StreamSummary]
) -> Iterator[ServerSentEvent]:
    """Enviar un stream como eventos SSE.

    `start` lo abre aquí dentro, así que un fallo al abrirlo también es un evento.
    `summary` es el schema con el que viaja el evento `done`.
    """
    try:
        stream = start()
        for step in stream:
            match step:
                case Progress():
                    yield ServerSentEvent(event="progress", data=asdict(step))
                case Reviewing():
                    yield ServerSentEvent(event="review", data=asdict(step))
                case text:
                    yield ServerSentEvent(event="token", data=text)
    except tuple(SERVICE_PROBLEMS) as exc:
        log.warning("estimation_stream_error", error_type=type(exc).__name__, error=str(exc))
        yield ServerSentEvent(event="error", data=SERVICE_PROBLEMS[type(exc)](exc, path))
        return

    yield ServerSentEvent(event="done", data=summary(**stream.result).model_dump(mode="json"))


@router.get("/context", response_model=PromptContext)
def read_prompt_context(
    project_type: ProjectType = ProjectType.WEB_SAAS,
    detail_level: DetailLevel = DetailLevel.MEDIUM,
    output_format: OutputFormat = OutputFormat.PHASES_TABLE,
    prompt_version: PromptVersion = DEFAULT_PROMPT,
    session_id: str | None = None,
) -> PromptContext:
    """Enseñar el mensaje de sistema que envía una petición con estas opciones, y sus ejemplos.

    Con `session_id`, el del próximo mensaje de esa conversación: termina con los
    hechos del proyecto que se conocen hasta ahora.

    Es de solo lectura: permite que un cliente muestre el prompt sin importar el
    servicio. El mensaje de sistema nunca lleva la descripción, así que no se pide.
    """
    settings = get_settings()
    choices = EstimationRequest.model_construct(
        description="",
        project_type=project_type,
        detail_level=detail_level,
        output_format=output_format,
    )
    session = sessions.get(session_id) if session_id else None
    system_prompt, _ = render_estimation_prompt(choices, prompt_version, session)
    return PromptContext(
        provider=settings.llm_provider,
        model=settings.llm_model,
        prompt_version=prompt_version,
        prompt_versions=list(PromptVersion),
        system_prompt=system_prompt,
        examples=[
            {"description": example.description, **example.estimation.model_dump()}
            for example in load_examples(version=prompt_version)
        ],
    )


@router.get("/usage", response_model=Usage)
def read_usage() -> Usage:
    """Enseñar lo que el servicio ha gastado hoy (UTC) y lo que queda del presupuesto diario.

    Es de solo lectura: los umbrales se fijan en la configuración, nunca por petición.
    """
    return Usage(**budget.usage())


@router.post("/estimate", response_model=EstimationResponse)
def create_estimation(
    request: EstimationRequest, prompt_version: PromptVersion = DEFAULT_PROMPT
) -> EstimationResponse:
    """Estimar el proyecto que describe una petición.

    `estimation` es la estimación como datos; `text`, la misma en Markdown y con el
    formato pedido. `prompt_version` elige las plantillas del prompt. Aquí no se captura
    ningún fallo: un guardrail, un presupuesto agotado y un error del proveedor se
    convierten en respuestas de problema 400, 429 y 502.
    """
    return EstimationResponse(**generate_estimation(request, prompt_version))


@router.post("/estimate/stream", response_class=EventSourceResponse)
def stream_estimation_events(
    request: EstimationRequest,
    http_request: Request,
    prompt_version: PromptVersion = DEFAULT_PROMPT,
) -> Iterator[ServerSentEvent]:
    """Enviar la estimación de una petición como Server-Sent Events.

    Los datos de cada evento son JSON:

    - `progress`: `attempt` y `phases`, cuántas fases lleva escritas el modelo.
      `attempt` sube cuando se rechaza una respuesta y el modelo la corrige.
    - `token`: una cadena con el siguiente trozo de la estimación. Hoy hay uno solo, con
      todo el texto: no se enseña nada antes de validarlo.
    - `done`: los campos de la respuesta de `/estimate` menos `text`, más
      `first_token_ms`. Es el último evento de un stream que termina bien.
    - `error`: un objeto de problema (RFC 9457) cuando un guardrail rechaza la petición,
      se agota el presupuesto diario o falla el proveedor. Para entonces el estado HTTP
      ya es 200, así que un fallo se comunica con este evento.
    """
    yield from sse_events(
        lambda: stream_estimation(request, prompt_version), http_request.url.path, StreamSummary
    )
