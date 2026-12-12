"""The one door to the models: every call of the service goes through here.

LiteLLM gives all providers the same interface, so the rest of the service
never names one. On top of it, this module adds:

- **Fallback.** A request for `LLM_MODEL` that keeps failing (after LiteLLM's
  own retries, within the timeout) is sent to `LLM_FALLBACK_MODEL`. A model
  chosen in the request has no fallback: whoever asks for a model gets that
  model or an error.
- **Cache.** An exchange already answered is served from Redis without calling
  anyone (`app.services.cache`).
- **Trace.** Each exchange leaves one `llm_call` log event with the model that
  answered, its tokens, cost, latency and whether it came from the cache.

`complete` answers in one piece; `stream` yields the text as it is written.
"""

import time
from collections.abc import Generator, Iterator, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import litellm
import structlog

from app.config import get_settings
from app.services import cache
from app.services.costs import call_cost

log = structlog.get_logger()

# No "Provider List: …" banners on stdout when a call fails: the failure is logged below.
litellm.suppress_debug_info = True

# One turn of a conversation: {"role": "user" | "assistant", "content": "..."}.
Message = dict[str, str]
# Text deltas while the model writes; the Completion is the generator's return value.
CompletionStream = Generator[str, None, "Completion"]

# What a provider reports when the answer is whole, as LiteLLM normalises it.
COMPLETE = "stop"


@dataclass(frozen=True)
class Completion:
    """One answer of a model. A cached answer spent nothing, so it carries no tokens."""

    text: str
    finish_reason: str
    input_tokens: int
    output_tokens: int
    model: str | None = None  # the model that answered; None = the one that was asked
    cache_hit: bool = False


class LLMServiceError(Exception):
    """The LLM provider failed or returned no usable estimation."""


@dataclass(frozen=True)
class Target:
    """A model as LiteLLM names it ("openai/gpt-4o-mini") and the key that opens it."""

    model: str
    api_key: str | None


# ---------------------------------------------------------------------------
# Who answers
# ---------------------------------------------------------------------------


def provider_of(model: str) -> str:
    """The provider of a model: its prefix ("anthropic/…"), else guessed from its name."""
    prefix, _, name = model.rpartition("/")
    if prefix:
        return prefix
    if name.startswith("claude"):
        return "anthropic"
    if name.startswith(("gpt", "o1", "o3", "o4", "chatgpt")):
        return "openai"
    return get_settings().llm_provider


def bare_name(model: str) -> str:
    """A model without its provider prefix, as the price table names it."""
    return model.rpartition("/")[2]


def _target(model: str, provider: str | None = None) -> Target:
    provider = provider or provider_of(model)
    key = get_settings().api_key_for(provider)
    return Target(
        model=f"{provider}/{bare_name(model)}",
        api_key=(key.get_secret_value().strip() or None) if key else None,
    )


def targets_for(model: str) -> list[Target]:
    """The models to try, in order: the fallback only backs the configured model."""
    settings = get_settings()
    if model != settings.llm_model:
        return [_target(model)]
    primary = _target(model, settings.llm_provider)
    fallback = _target(settings.llm_fallback_model) if settings.llm_fallback_model else None
    if fallback and not fallback.api_key:
        log.warning("fallback_without_api_key", model=fallback.model)
    return [primary, *([fallback] if fallback and fallback.api_key else [])]


# ---------------------------------------------------------------------------
# What is sent
# ---------------------------------------------------------------------------


def _request(
    target: Target,
    system: str,
    messages: Sequence[Message],
    max_tokens: int,
    reasoning_effort: str | None,
) -> dict[str, Any]:
    settings = get_settings()
    return {
        "model": target.model,
        "api_key": target.api_key,
        "messages": [{"role": "system", "content": system}, *messages],
        "max_tokens": max_tokens,
        "timeout": settings.llm_timeout_seconds,
        "num_retries": settings.llm_retries,
        # A model that does not reason ignores reasoning_effort instead of rejecting it.
        "drop_params": True,
        **({"reasoning_effort": reasoning_effort} if reasoning_effort else {}),
    }


def _key(
    model: str,
    system: str,
    messages: Sequence[Message],
    max_tokens: int,
    reasoning_effort: str | None,
) -> str:
    return cache.cache_key(
        system, messages, model, max_tokens=max_tokens, reasoning_effort=reasoning_effort
    )


# ---------------------------------------------------------------------------
# What comes back
# ---------------------------------------------------------------------------


def _completion(text: str, finish_reason: str | None, usage: Any, model: str) -> Completion:
    return Completion(
        text=text,
        finish_reason=finish_reason or "unknown",
        input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        model=bare_name(model),
    )


def _cached(key: str) -> Completion | None:
    """A stored answer, as a completion that cost nothing."""
    stored = cache.read(key)
    return (
        Completion(**{**stored, "input_tokens": 0, "output_tokens": 0, "cache_hit": True})
        if stored
        else None
    )


def _remember(key: str, completion: Completion) -> None:
    """Only whole answers are worth repeating: a truncated one deserves another try."""
    if completion.finish_reason == COMPLETE and completion.text.strip():
        cache.write(key, asdict(completion))


def _trace(
    completion: Completion, t0: float, *, asked: str, streaming: bool, fallback: bool = False
) -> Completion:
    """Leave the record of an exchange and hand the completion on."""
    model = completion.model or asked
    log.info(
        "llm_call",
        model=model,
        provider=provider_of(model),
        fallback=fallback,
        cache_hit=completion.cache_hit,
        streaming=streaming,
        finish_reason=completion.finish_reason,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cost_usd=completion_cost(completion, asked),
        latency_ms=round((time.perf_counter() - t0) * 1000),
    )
    return completion


def completion_cost(completion: Completion, asked: str) -> float | None:
    """Cost in USD of one answer: nothing from the cache, None for a model without a price."""
    if completion.cache_hit:
        return 0.0
    return call_cost(
        completion.model or bare_name(asked), completion.input_tokens, completion.output_tokens
    )


def _failed(target: Target, error: Exception, t0: float) -> None:
    log.warning(
        "llm_call_failed",
        model=target.model,
        error_type=type(error).__name__,
        error=str(error),
        latency_ms=round((time.perf_counter() - t0) * 1000),
    )


def _all_failed(targets: Sequence[Target], error: Exception | None) -> LLMServiceError:
    tried = ", ".join(target.model for target in targets)
    return LLMServiceError(f"LLM request failed ({tried}): {error}")


# ---------------------------------------------------------------------------
# The two calls
# ---------------------------------------------------------------------------


async def complete(
    model: str,
    system: str,
    messages: Sequence[Message],
    *,
    max_tokens: int,
    reasoning_effort: str | None = None,
) -> Completion:
    """Answer one system + conversation exchange in one piece."""
    t0 = time.perf_counter()
    key = _key(model, system, messages, max_tokens, reasoning_effort)
    if hit := _cached(key):
        return _trace(hit, t0, asked=model, streaming=False)

    targets, error = targets_for(model), None
    for target in targets:
        try:
            response = await litellm.acompletion(
                **_request(target, system, messages, max_tokens, reasoning_effort)
            )
        except Exception as failure:  # LiteLLM raises its own and the providers' errors
            _failed(target, error := failure, t0)
            continue
        choice = response.choices[0]
        completion = _completion(
            choice.message.content or "", choice.finish_reason, response.usage, response.model
        )
        _remember(key, completion)
        return _trace(
            completion, t0, asked=model, streaming=False, fallback=target is not targets[0]
        )
    raise _all_failed(targets, error) from error


def _deltas(chunks: Iterator[Any], model: str) -> CompletionStream:
    """The text of a LiteLLM stream; its return value is the completion it adds up to."""
    parts: list[str] = []
    finish_reason, usage = None, None
    for chunk in chunks:
        usage = getattr(chunk, "usage", None) or usage  # arrives in a last chunk
        model = getattr(chunk, "model", None) or model
        for choice in chunk.choices:
            finish_reason = choice.finish_reason or finish_reason
            if choice.delta.content:
                parts.append(choice.delta.content)
                yield choice.delta.content
    return _completion("".join(parts), finish_reason, usage, model)


def stream(
    model: str,
    system: str,
    messages: Sequence[Message],
    *,
    max_tokens: int,
    reasoning_effort: str | None = None,
) -> CompletionStream:
    """Stream one system + conversation exchange.

    A cached answer arrives as a single delta. The fallback only steps in while
    nothing has been written: half an answer from one model is not continued by another.
    """
    t0 = time.perf_counter()
    key = _key(model, system, messages, max_tokens, reasoning_effort)
    if hit := _cached(key):
        yield hit.text
        return _trace(hit, t0, asked=model, streaming=True)

    targets, error = targets_for(model), None
    for target in targets:
        written = False
        try:
            deltas = _deltas(
                litellm.completion(
                    **_request(target, system, messages, max_tokens, reasoning_effort),
                    stream=True,
                    stream_options={"include_usage": True},
                ),
                target.model,
            )
            while True:
                try:
                    delta = next(deltas)
                except StopIteration as done:
                    completion = done.value
                    break
                written = True
                yield delta
        except Exception as failure:
            _failed(target, error := failure, t0)
            if written:
                break
            continue
        _remember(key, completion)
        return _trace(
            completion, t0, asked=model, streaming=True, fallback=target is not targets[0]
        )
    raise _all_failed(targets, error) from error

