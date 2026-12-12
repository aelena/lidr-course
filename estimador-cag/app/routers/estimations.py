from collections.abc import Iterator

import structlog
from fastapi import APIRouter, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.config import get_settings
from app.problems import PROBLEM_RESPONSES, budget_exceeded_problem, llm_provider_problem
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
from app.services.budget import BudgetExceededError
from app.services.llm_service import LLMServiceError, generate_estimation, stream_estimation

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"], responses=PROBLEM_RESPONSES)

PROMPT_VERSION = DEFAULT_VERSION


@router.get("/context", response_model=PromptContext)
def read_prompt_context(
    project_type: ProjectType = ProjectType.WEB_SAAS,
    detail_level: DetailLevel = DetailLevel.MEDIUM,
    output_format: OutputFormat = OutputFormat.PHASES_TABLE,
) -> PromptContext:
    """Show the system message a request with these choices sends, and its examples.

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
    system_prompt, _ = render_estimation_prompt(choices, PROMPT_VERSION)
    return PromptContext(
        provider=settings.llm_provider,
        model=settings.llm_model,
        prompt_version=PROMPT_VERSION,
        prompt_versions=prompt_versions(),
        system_prompt=system_prompt,
        examples=[
            {**example, "total_cost_eur": example["total_cost"]}
            for example in load_examples(version=PROMPT_VERSION)
        ],
    )


@router.get("/usage", response_model=Usage)
def read_usage() -> Usage:
    """Show what the service has spent today (UTC) and what is left of the daily budget.

    Read-only: the thresholds are set in the configuration, never per request.
    """
    return Usage(**budget.usage())


@router.post("/estimate", response_model=EstimationResponse)
async def create_estimation(request: EstimationRequest) -> EstimationResponse:
    """Estimate the project a request describes.

    The prompt is rendered from the fields of the request and sent as two
    messages, system and user. Neither a provider failure nor a spent budget
    is caught here: they become 502 and 429 problem responses.
    """
    return EstimationResponse(**await generate_estimation(request, PROMPT_VERSION))


@router.post("/estimate/stream", response_class=EventSourceResponse)
def stream_estimation_events(
    request: EstimationRequest, http_request: Request
) -> Iterator[ServerSentEvent]:
    """Stream the estimation of a request as Server-Sent Events.

    The data of every event is JSON:

    - `token`: a string with the next piece of the estimation.
    - `done`: the fields of the `/estimate` response except `text`, plus
      `first_token_ms`. It is the last event of a successful stream.
    - `error`: a problem object (RFC 9457) when the provider fails or the daily
      budget is spent. The HTTP status is already 200 by then, so this event is
      how a failure is reported.
    """
    stream = stream_estimation(request, PROMPT_VERSION)
    try:
        for delta in stream:
            yield ServerSentEvent(event="token", data=delta)
    except LLMServiceError as exc:
        log.error("estimation_stream_error", error=str(exc))
        yield ServerSentEvent(event="error", data=llm_provider_problem(exc, http_request.url.path))
        return
    except BudgetExceededError as exc:
        yield ServerSentEvent(
            event="error", data=budget_exceeded_problem(exc, http_request.url.path)
        )
        return

    yield ServerSentEvent(event="done", data=StreamSummary(**stream.result).model_dump())
