"""Builds the CAG prompt and asks the model for an estimation.

The calls themselves go through `app.services.llm_wrapper`, which knows about
providers, fallback and cache; this module knows about estimations.

The model writes the estimation as markdown. `app.services.evaluation` reads
that markdown back to total the hours and to check its structure.

`generate_estimation` answers in one piece, for the HTTP endpoint.
`stream_estimation` yields the text as the model writes it, for the chat UI.
Both build the same system prompt and report the same metrics.
"""

import time
from collections.abc import Generator, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import structlog

from app.config import get_settings
from app.context.examples import (
    ExampleFormat,
    format_examples_for_prompt,
    select_examples,
)
from app.services import llm_wrapper
from app.services.budget import check_budget, record_spend
from app.services.evaluation import sum_task_hours
from app.services.llm_wrapper import (
    Completion,
    CompletionStream,
    LLMServiceError,
    Message,
    completion_cost,
    provider_of,
)

log = structlog.get_logger()

DEFAULT_MAX_TOKENS = 4096

# none: the transcription is sent as is.
# inline_cleaning: the system prompt says how to read a noisy transcription.
# two_phase: a first LLM call turns the transcription into a requirements list.
PreprocessingMode = Literal["none", "inline_cleaning", "two_phase"]

# How hard a reasoning model thinks before answering.
ReasoningEffort = Literal["low", "medium", "high"]


# ---------------------------------------------------------------------------
# Prompt building blocks
#
# The two output prompt variants live side by side so they can be compared
# in the live session (Block 3.4) by editing the ACTIVE_OUTPUT_PROMPT
# assignment below. Uvicorn `--reload` picks up the change automatically.
# ---------------------------------------------------------------------------

ROLE = (
    "You are a senior software consultant with 15+ years of experience in project "
    "estimation. Your task is to produce a detailed software project estimation based "
    "on a meeting transcription provided by the user."
)

# Estimated billing rates of a Spanish software agency; the examples use the same ones.
RATES = (
    "Price the work at Spanish market rates, in EUR and excluding VAT: approximately "
    "55 EUR/hour for development, 45 EUR/hour for UI/UX design, 40 EUR/hour for testing "
    "and QA, and 60 EUR/hour for analysis, data engineering, data migration and "
    "third-party integrations. Provide realistic, well-justified numbers."
)

EXAMPLES_INTRO = (
    "Below are reference estimations from previous projects. Use them as a guide "
    "for structure, level of detail, and realistic pricing. Adapt the content to "
    "match the specific project described in the transcription."
)

PROMPT_OUTPUT_BASIC = "Generate an estimation for the project described in the transcription."

PROMPT_OUTPUT_STRUCTURED = """\
Generate the estimation with this exact structure:

## Project summary
[2-3 sentences describing the project scope and goals]

## Task breakdown
| Task | Hours | Cost (EUR) |
[one row per task; cost = hours * the hourly rate of the profile doing it]

## Totals
- Total hours: [number]
- Total cost: [number] EUR
- Recommended team: [composition]
- Estimated duration: [weeks]

## Risks and assumptions
- [3-5 bullet points covering technical risks, scope assumptions, and external dependencies]"""

# >>> Block 3.4 live switch: change the right-hand side to PROMPT_OUTPUT_STRUCTURED
ACTIVE_OUTPUT_PROMPT = PROMPT_OUTPUT_BASIC

INLINE_CLEANING_BLOCK = """\
The transcription you receive is from a real meeting and may contain:
- Informal small talk you must ignore
- Implicit requirements you must surface explicitly
- Contradictions where you must trust the most recent statement
- Non-technical jargon you must interpret

Extract ONLY the functional and technical requirements relevant to the estimation."""

EXTRACTION_SYSTEM_PROMPT = (
    "You are an analyst. Read the meeting transcription and produce a clean, "
    "deduplicated bullet list of functional requirements, non-functional "
    "requirements, integrations, constraints and explicit deadlines. Ignore "
    "fillers, divagations and off-topic remarks. Output Markdown only."
)


@dataclass(frozen=True)
class GenerationOptions:
    """Per-request knobs that drive prompt construction and the LLM call."""

    preprocessing: PreprocessingMode = "none"
    example_format: ExampleFormat = "markdown"
    num_examples: int = 3
    use_examples: bool = True
    model: str | None = None
    max_tokens: int = DEFAULT_MAX_TOKENS
    reasoning_effort: ReasoningEffort | None = None


# ---------------------------------------------------------------------------
# System prompt construction
# ---------------------------------------------------------------------------


def build_system_prompt(
    example_format: ExampleFormat = "markdown",
    num_examples: int = 3,
    use_examples: bool = True,
    inline_cleaning: bool = False,
) -> str:
    """Assemble the system prompt with role, rates, output spec and (optionally) examples."""
    examples = (
        format_examples_for_prompt(select_examples(num_examples), example_format)
        if use_examples
        else ""
    )
    sections = (
        ROLE,
        INLINE_CLEANING_BLOCK if inline_cleaning else "",
        RATES,
        ACTIVE_OUTPUT_PROMPT,
        f"{EXAMPLES_INTRO}\n\n{examples}" if examples else "",
    )
    return "\n\n".join(filter(None, sections))


def system_prompt_for(opts: GenerationOptions) -> str:
    """The system prompt a call with these options sends."""
    return build_system_prompt(
        example_format=opts.example_format,
        num_examples=opts.num_examples,
        use_examples=opts.use_examples,
        inline_cleaning=opts.preprocessing == "inline_cleaning",
    )


def _drain(stream: CompletionStream) -> Completion:
    """Run a stream to its end, discarding the deltas."""
    while True:
        try:
            next(stream)
        except StopIteration as done:
            return done.value


def _user(content: str) -> list[Message]:
    return [{"role": "user", "content": content}]


# ---------------------------------------------------------------------------
# Main entrypoints
# ---------------------------------------------------------------------------


def _log_start(model: str, opts: GenerationOptions, **extra: Any) -> None:
    log.info(
        "generating_estimation",
        model=model,
        preprocessing=opts.preprocessing,
        example_format=opts.example_format,
        num_examples=opts.num_examples,
        use_examples=opts.use_examples,
        max_tokens=opts.max_tokens,
        reasoning_effort=opts.reasoning_effort,
        **extra,
    )


def _requirements(extraction: Completion | None) -> str | None:
    """The requirements list of a two-phase extraction, if there was one."""
    if extraction and not extraction.text.strip():
        raise LLMServiceError("The model extracted no requirements")
    return extraction.text.strip() if extraction else None


def _total_cost(calls: Sequence[Completion], asked: str) -> float | None:
    """Cost of all the calls of a request; None as soon as one of them has no known price."""
    costs = [completion_cost(call, asked) for call in calls]
    return None if None in costs else round(sum(costs), 8)


def _build_result(
    asked: str,
    extraction: Completion | None,
    completion: Completion,
    t0: float,
    **extra: Any,
) -> dict[str, Any]:
    estimation = completion.text.strip()
    if not estimation:
        raise LLMServiceError("The model returned an empty estimation")
    calls = [call for call in (extraction, completion) if call]
    model = completion.model or asked  # the fallback may have answered
    result = {
        "estimation": estimation,
        "model": model,
        "provider": provider_of(model),
        "finish_reason": completion.finish_reason,
        "total_hours": sum_task_hours(estimation),
        "input_tokens": sum(call.input_tokens for call in calls),
        "output_tokens": sum(call.output_tokens for call in calls),
        "latency_ms": round((time.perf_counter() - t0) * 1000),
        "cost_usd": _total_cost(calls, asked),
        "cache_hit": completion.cache_hit,
        "extracted_requirements": _requirements(extraction),
        **extra,
    }
    record_spend(result["cost_usd"], model=model)
    log.info(
        "estimation_generated",
        **{key: result[key] for key in result if key not in ("estimation", "extracted_requirements")},
    )
    return result


async def generate_estimation(
    transcription: str, opts: GenerationOptions | None = None
) -> dict[str, Any]:
    """Generate a software estimation from a meeting transcription using the configured LLM."""
    check_budget()
    opts = opts or GenerationOptions()
    model = opts.model or get_settings().llm_model
    complete = partial(llm_wrapper.complete, model, max_tokens=opts.max_tokens)
    t0 = time.perf_counter()

    _log_start(model, opts)

    extraction = (
        await complete(EXTRACTION_SYSTEM_PROMPT, _user(transcription))
        if opts.preprocessing == "two_phase"
        else None
    )
    completion = await complete(
        system_prompt_for(opts),
        _user(_requirements(extraction) or transcription),
        reasoning_effort=opts.reasoning_effort,
    )
    return _build_result(model, extraction, completion, t0)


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
    messages: Sequence[Message], opts: GenerationOptions | None = None
) -> EstimationStream:
    """Stream the answer to a conversation whose last message is the user's.

    Earlier turns travel after the system prompt, so the user can follow up on
    an estimation. Nothing is sent to the provider until the stream is iterated.
    """
    return EstimationStream(_estimation_deltas(list(messages), opts or GenerationOptions()))


def _estimation_deltas(
    messages: list[Message], opts: GenerationOptions
) -> Generator[str, None, dict[str, Any]]:
    check_budget()  # runs when iteration starts: nothing has been sent yet
    model = opts.model or get_settings().llm_model
    stream = partial(llm_wrapper.stream, model, max_tokens=opts.max_tokens)
    t0 = time.perf_counter()
    _log_start(model, opts, turns=len(messages), streaming=True)

    extraction = (
        _drain(stream(EXTRACTION_SYSTEM_PROMPT, messages[-1:]))
        if opts.preprocessing == "two_phase"
        else None
    )
    if requirements := _requirements(extraction):
        messages = [*messages[:-1], {**messages[-1], "content": requirements}]

    first_token_ms = None
    deltas = stream(system_prompt_for(opts), messages, reasoning_effort=opts.reasoning_effort)
    while True:
        try:
            delta = next(deltas)
        except StopIteration as done:
            completion = done.value
            break
        if first_token_ms is None:
            first_token_ms = round((time.perf_counter() - t0) * 1000)
        yield delta
    return _build_result(model, extraction, completion, t0, first_token_ms=first_token_ms)
