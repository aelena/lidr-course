from collections.abc import Iterator

import structlog
from fastapi import APIRouter, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.schemas.estimation import (
    EstimationRequest,
    EstimationResponse,
    StreamEstimationRequest,
)
from app.services.evaluation import evaluate_estimation_structure
from app.services.llm_service import (
    GenerationOptions,
    LLMServiceError,
    generate_estimation,
    stream_estimation,
)

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"])


def _options(request: EstimationRequest) -> GenerationOptions:
    return GenerationOptions(
        preprocessing=request.preprocessing,
        example_format=request.example_format,
        num_examples=request.num_examples,
        use_examples=request.use_examples,
        model=request.model,
        max_tokens=request.max_tokens,
        thinking_budget=request.thinking_budget,
    )


def _validation(request: EstimationRequest, result: dict) -> dict | None:
    return (
        evaluate_estimation_structure(result["estimation"], result["finish_reason"])
        if request.evaluate
        else None
    )


@router.post("/estimate", response_model=EstimationResponse)
async def create_estimation(request: EstimationRequest) -> EstimationResponse:
    """Receive a meeting transcription and return a software project estimation."""
    try:
        result = await generate_estimation(request.transcription, _options(request))
    except LLMServiceError as exc:
        log.error("estimation_endpoint_error", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))

    return EstimationResponse(**result, validation=_validation(request, result))


@router.post("/estimate/stream", response_class=EventSourceResponse)
def stream_estimation_events(request: StreamEstimationRequest) -> Iterator[ServerSentEvent]:
    """Stream a software project estimation as Server-Sent Events.

    The data of every event is JSON:

    - `token`: a string with the next piece of the estimation.
    - `done`: the fields of the `/estimate` response except `estimation`, plus
      `first_token_ms`. It is the last event of a successful stream.
    - `error`: `{"detail": "..."}` when the provider fails. The HTTP status is
      already 200 by then, so this event is how a failure is reported.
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
        yield ServerSentEvent(event="error", data={"detail": str(exc)})
        return

    result = stream.result
    summary = {key: value for key, value in result.items() if key != "estimation"}
    yield ServerSentEvent(
        event="done", data={**summary, "validation": _validation(request, result)}
    )
