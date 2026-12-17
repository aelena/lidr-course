"""The one door to the models: every call of the service goes through here.

LiteLLM gives all providers the same interface, so the rest of the service
never names one. On top of it, this module adds:

- **Fallback.** A request for `LLM_MODEL` that keeps failing (after LiteLLM's
  own retries, within the timeout) is sent to `LLM_FALLBACK_MODEL`. A model
  chosen in the request has no fallback: whoever asks for a model gets that
  model or an error.
- **Structure.** With `response_format`, the provider is told to answer with the
  JSON of a Pydantic model. Whether it did is for the caller to check.
- **Trace.** Each call leaves one `llm_call` log event with the model that
  answered, its tokens, cost and latency.

`stream` is the only call that writes; `complete` is the same call, drained.
`embed` and `moderation` turn a text into a vector and into a list of flags;
`upload_file` leaves a file where a later call can name it.
"""

import time
from collections.abc import Generator, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import litellm
import structlog
from pydantic import BaseModel

from app.config import get_settings
from app.services.costs import call_cost

log = structlog.get_logger()

# No "Provider List: …" banners on stdout when a call fails: the failure is logged below.
litellm.suppress_debug_info = True

# One message: {"role": "user" | "assistant", "content": "..."}. The content is a list of
# parts when files travel with the text.
Message = dict[str, Any]
# Text deltas while the model writes; the Completion is the generator's return value.
CompletionStream = Generator[str, None, "Completion"]


@dataclass(frozen=True)
class Completion:
    """One answer of a model."""

    text: str
    finish_reason: str
    input_tokens: int
    output_tokens: int
    model: str | None = None  # the model that answered; None = the one that was asked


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
    if name.startswith(("gpt", "o1", "o3", "o4", "chatgpt", "text-embedding")):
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


def _has_files(messages: Sequence[Message]) -> bool:
    return any(isinstance(message["content"], list) for message in messages)


# ---------------------------------------------------------------------------
# What is sent
# ---------------------------------------------------------------------------


def _request(
    target: Target,
    system: str,
    messages: Sequence[Message],
    max_tokens: int,
    reasoning_effort: str | None,
    response_format: type[BaseModel] | None,
    temperature: float | None,
) -> dict[str, Any]:
    settings = get_settings()
    return {
        "model": target.model,
        "api_key": target.api_key,
        "messages": [{"role": "system", "content": system}, *messages],
        "max_tokens": max_tokens,
        "timeout": settings.llm_timeout_seconds,
        "num_retries": settings.llm_retries,
        # A parameter the model does not know is dropped instead of rejected.
        "drop_params": True,
        **({"reasoning_effort": reasoning_effort} if reasoning_effort else {}),
        **({"response_format": response_format} if response_format else {}),
        **({} if temperature is None else {"temperature": temperature}),
        "stream": True,
        "stream_options": {"include_usage": True},
    }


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


def _trace(completion: Completion, t0: float, *, asked: str, fallback: bool) -> Completion:
    """Leave the record of a call and hand the completion on."""
    model = completion.model or asked
    log.info(
        "llm_call",
        model=model,
        provider=provider_of(model),
        fallback=fallback,
        finish_reason=completion.finish_reason,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cost_usd=completion_cost(completion, asked),
        latency_ms=round((time.perf_counter() - t0) * 1000),
    )
    return completion


def completion_cost(completion: Completion, asked: str) -> float | None:
    """Cost in USD of one answer; None for a model without a price."""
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
# The call
# ---------------------------------------------------------------------------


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
    response_format: type[BaseModel] | None = None,
    temperature: float | None = None,
) -> CompletionStream:
    """Stream one system + conversation exchange.

    The fallback only steps in while nothing has been written: half an answer
    from one model is not continued by another.
    """
    t0 = time.perf_counter()
    targets, error = targets_for(model), None
    if _has_files(messages):  # a file only exists at the provider it was uploaded to
        home = provider_of(targets[0].model)
        targets = [target for target in targets if provider_of(target.model) == home]
    for target in targets:
        written = False
        try:
            deltas = _deltas(
                litellm.completion(
                    **_request(
                        target, system, messages, max_tokens,
                        reasoning_effort, response_format, temperature,
                    )  # fmt: skip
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
        return _trace(completion, t0, asked=model, fallback=target is not targets[0])
    raise _all_failed(targets, error) from error


def complete(*args: Any, **kwargs: Any) -> Completion:
    """The completion of a `stream` nobody needs to watch. Same arguments."""
    deltas = stream(*args, **kwargs)
    while True:
        try:
            next(deltas)
        except StopIteration as done:
            return done.value


# The service keeps no list of what it uploads: the provider deletes it after a day.
FILE_TTL_SECONDS = 86_400


def upload_file(name: str, content: bytes, media_type: str) -> str:
    """Leave a file in the Files API of the configured provider and return its identifier."""
    settings = get_settings()
    target = _target(settings.llm_model, settings.llm_provider)
    try:
        file = litellm.create_file(
            file=(name, content, media_type),
            purpose="user_data",
            expires_after={"anchor": "created_at", "seconds": FILE_TTL_SECONDS},
            custom_llm_provider=settings.llm_provider,
            api_key=target.api_key,
            timeout=settings.llm_timeout_seconds,
        )
    except Exception as failure:
        log.warning("file_upload_failed", error_type=type(failure).__name__, error=str(failure))
        raise LLMServiceError(f"The file '{name}' could not be uploaded: {failure}") from failure
    log.info("file_uploaded", provider=settings.llm_provider, file_id=file.id, bytes=len(content))
    return file.id


def embed(text: str) -> tuple[list[float], float | None] | None:
    """The vector of a text and its cost; None when the embedding model cannot be asked."""
    target = _target(model := get_settings().embedding_model)
    if not target.api_key:
        return None
    try:
        response = litellm.embedding(
            model=target.model, input=[text], api_key=target.api_key,
            timeout=get_settings().llm_timeout_seconds,
        )  # fmt: skip
    except Exception as failure:
        log.warning("embedding_failed", error_type=type(failure).__name__, error=str(failure))
        return None
    return response.data[0]["embedding"], call_cost(bare_name(model), response.usage.prompt_tokens, 0)


def moderation(text: str) -> list[str]:
    """The categories a moderation model flags in a text; none when it cannot be asked.

    It fails open: the moderation of a provider that is down must not stop the service.
    """
    if not (model := get_settings().moderation_model):
        return []
    target = _target(model, "openai")
    if not target.api_key:
        return []
    try:
        response = litellm.moderation(
            input=text, model=bare_name(target.model), api_key=target.api_key,
            timeout=get_settings().llm_timeout_seconds,
        )  # fmt: skip
        categories = response.results[0].categories
        found = categories if isinstance(categories, dict) else categories.model_dump()
    except Exception as failure:
        log.warning("moderation_failed", error_type=type(failure).__name__, error=str(failure))
        return []
    return [category for category, flagged in found.items() if flagged]
