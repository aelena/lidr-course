"""Asks the model for the estimation of a request.

The prompt is rendered by `app.prompts.loader` from the fields of the request;
the call goes through `app.services.llm_wrapper`; `app.guardrails` watches both
ends. This module joins them and holds the model to the contract: the answer is
the JSON of an `Estimation` that fits the request, or the model is told what is
wrong with it and asked again.

There is one pipeline, `stream_estimation`. It reports progress while the model
writes and yields the estimation once it is known to be good: text that may yet
be rejected is never shown. `generate_estimation` is the same, drained.
"""

import time
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from typing import Any

import structlog
from pydantic import ValidationError

from app.config import get_settings
from app.guardrails.input import moderate, screen
from app.guardrails.output import review, settle
from app.prompts.loader import DEFAULT_VERSION, render_estimation_prompt
from app.render import render
from app.schemas.estimation import EstimationRequest
from app.schemas.result import Estimation
from app.services import cache, llm_wrapper, semantic_cache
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
# Appears once per phase in the JSON the model is writing (inside a text it would be escaped).
PHASE_MARK = '"hours"'


@dataclass(frozen=True)
class Progress:
    """How far the model is: figures only, because nothing it wrote has been checked yet."""

    attempt: int
    phases: int


@dataclass(frozen=True)
class Answer:
    """A good estimation and what it took to get it."""

    estimation: Estimation
    completions: tuple[Completion, ...]
    costs: tuple[float | None, ...]
    first_token_ms: int | None
    warnings: tuple[str, ...] = ()  # what the model was asked to fix and did not


# What a stream yields: progress, then the text. The return value is the result.
Pipeline = Generator[Progress | str, None, dict[str, Any]]


# ---------------------------------------------------------------------------
# Holding the model to the contract
# ---------------------------------------------------------------------------


def read(text: str, request: EstimationRequest) -> tuple[Estimation | None, list[str]]:
    """The estimation a model wrote, if it can be used, and everything wrong with it."""
    # A model without structured output may wrap the JSON in a code fence.
    body = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        estimation = settle(Estimation.model_validate_json(body), request)
    except ValidationError as error:
        return None, [
            f"{'.'.join(map(str, e['loc'])) or 'answer'}: {e['msg']}" for e in error.errors()
        ]
    blocking, fixable = review(estimation, request)
    return None if blocking else estimation, blocking + fixable


def _correction(completion: Completion, problems: list[str]) -> list[Message]:
    """The two turns that send an answer back to the model with what is wrong with it."""
    cut = "It was cut off at the length limit: be briefer.\n" if completion.finish_reason == "length" else ""
    listed = "\n".join(f"- {problem}" for problem in problems)
    return [
        {"role": "assistant", "content": completion.text or "(empty)"},
        {
            "role": "user",
            "content": f"That answer cannot be used.\n{cut}{listed}\n"
            "Return the whole JSON object again with this corrected and the rest unchanged.",
        },
    ]


def _elapsed_ms(t0: float) -> int:
    return round((time.perf_counter() - t0) * 1000)


def _watch(
    deltas: llm_wrapper.CompletionStream, attempt: int, t0: float
) -> Generator[Progress, None, tuple[Completion, int | None]]:
    """Turn the text of a model into progress; return the completion and when it started."""
    text, phases, started = "", -1, None
    while True:
        try:
            text += next(deltas)
        except StopIteration as done:
            return done.value, started
        started = _elapsed_ms(t0) if started is None else started
        if (written := text.count(PHASE_MARK)) != phases:
            phases = written
            yield Progress(attempt, phases)


def _ask(
    request: EstimationRequest, model: str, system: str, messages: list[Message], t0: float
) -> Generator[Progress, None, Answer]:
    """Ask until the answer is good, at most `LLM_REPAIRS` times more than once.

    When the attempts run out, the last answer is taken if it is usable.
    """
    completions, costs, first_token_ms = (), (), None
    last = get_settings().llm_repairs + 1
    for attempt in range(1, last + 1):
        completion, started = yield from _watch(
            llm_wrapper.stream(
                model, system, messages, max_tokens=MAX_TOKENS, response_format=Estimation
            ),
            attempt,
            t0,
        )
        first_token_ms = started if attempt == 1 else first_token_ms
        cost = completion_cost(completion, model)
        record_spend(cost, model=completion.model or model)  # a rejected answer is paid for too
        completions, costs = (*completions, completion), (*costs, cost)

        estimation, problems = read(completion.text, request)
        if estimation and (not problems or attempt == last):
            return Answer(estimation, completions, costs, first_token_ms, tuple(problems))
        log.warning("estimation_rejected", attempt=attempt, problems=problems)
        messages = [*messages, *_correction(completion, problems)]
    raise LLMServiceError(
        f"The model returned no usable estimation in {len(completions)} attempts: "
        + "; ".join(problems)
    )


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------


def _result(
    request: EstimationRequest, version: str, estimation: Estimation, model: str, t0: float,
    **metrics: Any,
) -> dict[str, Any]:  # fmt: skip
    """What a request reports: the estimation, the prompt that produced it and what it cost."""
    metrics = {
        "prompt_version": version,
        "model": model,
        "provider": provider_of(model),
        "finish_reason": "stop",
        "attempts": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "latency_ms": _elapsed_ms(t0),
        "cost_usd": 0.0,
        "cache_hit": False,
        "cache": None,
        "similarity": None,
        "warnings": [],
        **metrics,
    }
    log.info("estimation_generated", **metrics)
    return {"text": render(estimation, request), "estimation": estimation, **metrics}


def total(costs: tuple[float | None, ...]) -> float | None:
    """The sum of some costs; unknown as soon as one of them is."""
    return None if None in costs else round(sum(costs), 8)


def _spent(answer: Answer, searched: tuple[float | None, ...]) -> dict[str, Any]:
    """The metrics of an answer, with every attempt added up, and the cost of the search before it."""
    return {
        "finish_reason": answer.completions[-1].finish_reason,
        "attempts": len(answer.completions),
        "input_tokens": sum(c.input_tokens for c in answer.completions),
        "output_tokens": sum(c.output_tokens for c in answer.completions),
        "cost_usd": total(searched + answer.costs),
        "first_token_ms": answer.first_token_ms,
        "warnings": list(answer.warnings),
    }


def answer_messages(
    request: EstimationRequest, version: str, system: str, messages: list[Message],
    masked: dict[str, int], *, by_meaning: bool = True,
) -> Pipeline:  # fmt: skip
    """Answer the last of some messages.

    The exact cache always applies, because its key covers the whole exchange.
    The semantic one compares descriptions alone, so it only serves a question
    with nothing before it: `by_meaning` says whether this is one.
    """
    asked, t0 = get_settings().llm_model, time.perf_counter()

    def question(*messages: Message) -> str:
        return cache.cache_key(
            system, messages, asked, max_tokens=MAX_TOKENS, schema=Estimation.model_json_schema()
        )

    def reuse(stored: dict[str, Any], kind: str, **metrics: Any) -> dict[str, Any]:
        return _result(
            request, version, Estimation(**stored["estimation"]), stored["model"], t0,
            cache_hit=True, cache=kind, first_token_ms=_elapsed_ms(t0), masked=masked, **metrics,
        )  # fmt: skip

    # The cheapest first: an exact match is free, so not even the budget is checked.
    key = question(*messages)
    if stored := cache.read(key):
        result = reuse(stored, "exact")
        yield result["text"]
        return result

    check_budget()
    moderate(request)  # a cached question already went through it

    # All that shapes the answer except the description, which is compared by its meaning.
    bucket, found = "", semantic_cache.Lookup()
    if by_meaning:
        user = messages[-1]
        bucket = question({**user, "content": user["content"].replace(request.description, "")})
        found = semantic_cache.lookup(bucket, request.description)
    for cost in found.costs:
        record_spend(cost)
    if found.hit:
        cache.write(key, found.hit.answer)  # the next time, this wording is an exact match
        result = reuse(
            found.hit.answer, "semantic",
            similarity=found.hit.similarity, cost_usd=total(found.costs),
        )  # fmt: skip
        yield result["text"]
        return result

    answer = yield from _ask(request, asked, system, messages, t0)
    model = answer.completions[-1].model or asked  # the fallback may have answered
    if not answer.warnings:  # one that could be better deserves another try
        stored = {"estimation": answer.estimation.model_dump(mode="json"), "model": model}
        cache.write(key, stored)
        semantic_cache.store(bucket, request.description, found.vector, stored)
    result = _result(
        request, version, answer.estimation, model, t0, masked=masked, **_spent(answer, found.costs)
    )
    yield result["text"]
    return result


class EstimationStream:
    """The progress of an estimation and, at the end, its text.

    Once iterated to the end, `result` holds the dict `generate_estimation` returns.
    """

    def __init__(self, pipeline: Pipeline) -> None:
        self._pipeline = pipeline
        self.result: dict[str, Any] | None = None

    def __iter__(self) -> Iterator[Progress | str]:
        self.result = yield from self._pipeline


def stream_estimation(
    request: EstimationRequest, version: str = DEFAULT_VERSION
) -> EstimationStream:
    """Stream the estimation of a request.

    The request is screened and the prompt rendered here, so a refused request
    or an unknown version fails before any event is sent. Nothing reaches the
    provider until the stream is iterated.
    """
    request, masked = screen(request)
    system, user = render_estimation_prompt(request, version)
    log.info(
        "generating_estimation",
        prompt_version=version,
        project_type=request.project_type,
        detail_level=request.detail_level,
        output_format=request.output_format,
        description_chars=len(request.description),
    )
    return EstimationStream(
        answer_messages(request, version, system, [{"role": "user", "content": user}], masked)
    )


def generate_estimation(
    request: EstimationRequest, version: str = DEFAULT_VERSION
) -> dict[str, Any]:
    """Estimate the project of a request with the given version of the prompt."""
    stream = stream_estimation(request, version)
    for _ in stream:
        pass
    return stream.result
