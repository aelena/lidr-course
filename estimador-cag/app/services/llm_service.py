"""Asks the model for the estimation of a request.

The prompt is rendered by `app.prompts.loader` from the fields of the request;
the call goes through `app.services.llm_wrapper`, which knows about providers,
fallback and cache. This module joins the two and reports what the call cost.

`generate_estimation` answers in one piece; `stream_estimation` yields the
text as the model writes it. Both send the same two messages, system and user,
and report the same metrics.
"""

import time
from collections.abc import Generator, Iterator
from typing import Any

import structlog

from app.config import get_settings
from app.prompts.loader import DEFAULT_VERSION, render_estimation_prompt
from app.schemas.estimation import EstimationRequest
from app.services import llm_wrapper
from app.services.budget import check_budget, record_spend
from app.services.llm_wrapper import (
    Completion,
    LLMServiceError,
    Message,
    completion_cost,
    provider_of,
)

log = structlog.get_logger()

MAX_TOKENS = 4096


def _messages(request: EstimationRequest, version: str) -> tuple[str, list[Message]]:
    """The system message and the conversation, a single user turn, of a request."""
    system, user = render_estimation_prompt(request, version)
    log.info(
        "generating_estimation",
        prompt_version=version,
        project_type=request.project_type,
        detail_level=request.detail_level,
        output_format=request.output_format,
        description_chars=len(request.description),
    )
    return system, [{"role": "user", "content": user}]


def _cost(completion: Completion, asked: str) -> float | None:
    cost = completion_cost(completion, asked)
    return None if cost is None else round(cost, 8)


def _result(
    asked: str, version: str, completion: Completion, t0: float, **extra: Any
) -> dict[str, Any]:
    """What a request reports: the text, the prompt that produced it and what it cost."""
    text = completion.text.strip()
    if not text:
        raise LLMServiceError("The model returned an empty estimation")
    model = completion.model or asked  # the fallback may have answered
    result = {
        "text": text,
        "prompt_version": version,
        "model": model,
        "provider": provider_of(model),
        "finish_reason": completion.finish_reason,
        "input_tokens": completion.input_tokens,
        "output_tokens": completion.output_tokens,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
        "cost_usd": _cost(completion, asked),
        "cache_hit": completion.cache_hit,
        **extra,
    }
    record_spend(result["cost_usd"], model=model)
    log.info("estimation_generated", **{key: result[key] for key in result if key != "text"})
    return result


async def generate_estimation(
    request: EstimationRequest, version: str = DEFAULT_VERSION
) -> dict[str, Any]:
    """Estimate the project of a request with the given version of the prompt."""
    system, messages = _messages(request, version)
    check_budget()
    model, t0 = get_settings().llm_model, time.perf_counter()
    completion = await llm_wrapper.complete(model, system, messages, max_tokens=MAX_TOKENS)
    return _result(model, version, completion, t0)


class EstimationStream:
    """The text deltas of an estimation, as the model writes them.

    Once iterated to the end, `result` holds the same dict that
    `generate_estimation` returns, plus `first_token_ms`.
    """

    def __init__(self, deltas: Generator[str, None, dict[str, Any]]) -> None:
        self._deltas = deltas
        self.result: dict[str, Any] | None = None

    def __iter__(self) -> Iterator[str]:
        self.result = yield from self._deltas


def stream_estimation(
    request: EstimationRequest, version: str = DEFAULT_VERSION
) -> EstimationStream:
    """Stream the estimation of a request.

    The prompt is rendered here, so an unknown version fails before any event
    is sent. Nothing reaches the provider until the stream is iterated.
    """
    return EstimationStream(_deltas(*_messages(request, version), version))


def _deltas(
    system: str, messages: list[Message], version: str
) -> Generator[str, None, dict[str, Any]]:
    check_budget()  # runs when iteration starts: nothing has been sent yet
    model, t0 = get_settings().llm_model, time.perf_counter()
    first_token_ms = None
    deltas = llm_wrapper.stream(model, system, messages, max_tokens=MAX_TOKENS)
    while True:
        try:
            delta = next(deltas)
        except StopIteration as done:
            completion = done.value
            break
        if first_token_ms is None:
            first_token_ms = round((time.perf_counter() - t0) * 1000)
        yield delta
    return _result(model, version, completion, t0, first_token_ms=first_token_ms)
