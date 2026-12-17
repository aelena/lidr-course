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
    generate_estimation,
    stream_estimation,
)
from app.sessions import sessions

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"], responses=PROBLEM_RESPONSES)

# The versions found on disk when the API starts: one of them, or a 422.
PromptVersion = StrEnum("PromptVersion", {version: version for version in prompt_versions()})
DEFAULT_PROMPT = PromptVersion(DEFAULT_VERSION)


def sse_events(
    start: Callable[[], EstimationStream], path: str, summary: type[StreamSummary]
) -> Iterator[ServerSentEvent]:
    """Send a stream as events; `start` opens it here, so its own failures are events too."""
    try:
        stream = start()
        for step in stream:
            yield (
                ServerSentEvent(event="progress", data=asdict(step))
                if isinstance(step, Progress)
                else ServerSentEvent(event="token", data=step)
            )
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
    """Show the system message a request with these choices sends, and its examples.

    With `session_id`, that of the next message of the conversation: it ends with
    the facts of the project known so far.

    Read-only: it lets a client display the prompt without importing the service.
    The system message never holds the description, so none is needed here.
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
    """Show what the service has spent today (UTC) and what is left of the daily budget.

    Read-only: the thresholds are set in the configuration, never per request.
    """
    return Usage(**budget.usage())


@router.post("/estimate", response_model=EstimationResponse)
def create_estimation(
    request: EstimationRequest, prompt_version: PromptVersion = DEFAULT_PROMPT
) -> EstimationResponse:
    """Estimate the project a request describes.

    `estimation` is the estimation as data; `text`, the same in Markdown and in
    the requested layout. `prompt_version` picks the templates of the prompt.
    Nothing that goes wrong is caught here: a guardrail, a spent budget and a
    provider failure become 400, 429 and 502 problem responses.
    """
    return EstimationResponse(**generate_estimation(request, prompt_version))


@router.post("/estimate/stream", response_class=EventSourceResponse)
def stream_estimation_events(
    request: EstimationRequest,
    http_request: Request,
    prompt_version: PromptVersion = DEFAULT_PROMPT,
) -> Iterator[ServerSentEvent]:
    """Stream the estimation of a request as Server-Sent Events.

    The data of every event is JSON:

    - `progress`: `attempt` and `phases`, how many phases the model has written so
      far. `attempt` goes up when an answer is rejected and the model corrects it.
    - `token`: a string with the next piece of the estimation. Today there is one,
      with the whole text: nothing is shown before it has been validated.
    - `done`: the fields of the `/estimate` response except `text`, plus
      `first_token_ms`. It is the last event of a successful stream.
    - `error`: a problem object (RFC 9457) when a guardrail refuses the request, the
      daily budget is spent or the provider fails. The HTTP status is already 200 by then, so this event is
      how a failure is reported.
    """
    yield from sse_events(
        lambda: stream_estimation(request, prompt_version), http_request.url.path, StreamSummary
    )
