from collections.abc import Iterator

import structlog
from fastapi import APIRouter, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.config import get_settings
from app.context.examples import render_estimation, select_examples, total_cost, total_hours
from app.problems import PROBLEM_RESPONSES, budget_exceeded_problem, llm_provider_problem
from app.schemas.estimation import (
    EstimationResponse,
    PromptContext,
    StreamEstimationRequest,
    TranscriptionRequest,
    Usage,
)
from app.services import budget
from app.services.budget import BudgetExceededError
from app.services.evaluation import evaluate_estimation_structure
from app.services.llm_service import (
    GenerationOptions,
    LLMServiceError,
    generate_estimation,
    stream_estimation,
    system_prompt_for,
)

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"], responses=PROBLEM_RESPONSES)


def _options(request: TranscriptionRequest) -> GenerationOptions:
    return GenerationOptions(
        preprocessing=request.preprocessing,
        example_format=request.example_format,
        num_examples=request.num_examples,
        use_examples=request.use_examples,
        model=request.model,
        max_tokens=request.max_tokens,
        reasoning_effort=request.reasoning_effort,
    )


def _validation(request: TranscriptionRequest, result: dict) -> dict | None:
    return (
        evaluate_estimation_structure(result["estimation"], result["finish_reason"])
        if request.evaluate
        else None
    )


@router.get("/context", response_model=PromptContext)
def read_prompt_context() -> PromptContext:
    """Show the system prompt and the past estimations a default request sends.

    Read-only: it lets a client display the CAG context without importing the service.
    """
    options, settings = GenerationOptions(), get_settings()
    examples = select_examples(options.num_examples) if options.use_examples else []
    return PromptContext(
        provider=settings.llm_provider,
        model=options.model or settings.llm_model,
        system_prompt=system_prompt_for(options),
        examples=[
            {
                "title": example["title"],
                "meeting_summary": example["meeting_summary"],
                "estimation": render_estimation(example),
                "total_hours": total_hours(example),
                "total_cost_eur": total_cost(example),
            }
            for example in examples
        ],
    )


@router.get("/usage", response_model=Usage)
def read_usage() -> Usage:
    """Show what the service has spent today (UTC) and what is left of the daily budget.

    Read-only: the thresholds are set in the configuration, never per request.
    """
    return Usage(**budget.usage())


@router.post("/estimate", response_model=EstimationResponse)
async def create_estimation(request: TranscriptionRequest) -> EstimationResponse:
    """Receive a meeting transcription and return a software project estimation.

    Neither a provider failure nor a spent budget is caught here: they become
    502 and 429 problem responses.
    """
    result = await generate_estimation(request.transcription, _options(request))
    return EstimationResponse(**result, validation=_validation(request, result))


@router.post("/estimate/stream", response_class=EventSourceResponse)
def stream_estimation_events(
    request: StreamEstimationRequest, http_request: Request
) -> Iterator[ServerSentEvent]:
    """Stream a software project estimation as Server-Sent Events.

    The data of every event is JSON:

    - `token`: a string with the next piece of the estimation.
    - `done`: the fields of the `/estimate` response except `estimation`, plus
      `first_token_ms`. It is the last event of a successful stream.
    - `error`: a problem object (RFC 9457) when the provider fails or the daily
      budget is spent. The HTTP status is already 200 by then, so this event is
      how a failure is reported.
    """
    conversation = [
        *(turn.model_dump() for turn in request.history),
        {"role": "user", "content": request.transcription},
    ]
    stream = stream_estimation(conversation, _options(request))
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

    result = stream.result
    summary = {key: value for key, value in result.items() if key != "estimation"}
    yield ServerSentEvent(
        event="done", data={**summary, "validation": _validation(request, result)}
    )
