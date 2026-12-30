"""La única puerta a los modelos: todas las llamadas del servicio pasan por aquí.

LiteLLM da a todos los proveedores la misma interfaz, así que el resto del
servicio nunca nombra a ninguno. Sobre ella, este módulo añade:

- **Reserva.** Una petición a `LLM_MODEL` que sigue fallando (tras los
  reintentos del propio LiteLLM y dentro del tiempo límite) se envía a
  `LLM_FALLBACK_MODEL`. Cualquier otro modelo, como `MEMORY_MODEL`, no tiene
  reserva: quien lo pide recibe ese modelo o un error.
- **Estructura.** Con `response_format` se le indica al proveedor que responda
  con el JSON de un modelo de Pydantic. Comprobar si lo ha hecho es cosa de quien
  llama.
- **Traza.** Cada llamada respondida deja en el log un evento `llm_call` con el
  modelo que respondió, sus tokens, su coste y su latencia.

`stream` es la única llamada que escribe texto; `complete` es la misma, consumida
hasta el final. `embed` y `moderation` convierten un texto en un vector y en una
lista de avisos; `upload_file` deja un archivo donde una llamada posterior puede
nombrarlo.

Casi todo es borde impuro: red, reloj, log y configuración. Son puras las
funciones pequeñas que dan forma a los datos: `bare_name`, `_has_files`,
`_completion` y `_all_failed`.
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

# Sin los avisos "Provider List: …" en stdout cuando falla una llamada: el fallo va al log.
litellm.suppress_debug_info = True

# Un mensaje: {"role": "user" | "assistant", "content": "..."}. El contenido es una lista de
# partes cuando con el texto viajan archivos.
Message = dict[str, Any]
# Fragmentos de texto mientras el modelo escribe; el generador devuelve al final la Completion.
CompletionStream = Generator[str, None, "Completion"]


@dataclass(frozen=True)
class Completion:
    """Una respuesta de un modelo."""

    text: str
    finish_reason: str
    input_tokens: int
    output_tokens: int
    model: str | None = None  # el modelo que respondió; None = el que se pidió


class LLMServiceError(Exception):
    """El proveedor del LLM ha fallado o no ha devuelto una estimación utilizable."""


@dataclass(frozen=True)
class Target:
    """Un modelo como lo nombra LiteLLM ("openai/gpt-4o-mini") y la clave que lo abre."""

    model: str
    api_key: str | None


# ---------------------------------------------------------------------------
# Quién responde
# ---------------------------------------------------------------------------


def provider_of(model: str) -> str:
    """El proveedor de un modelo: su prefijo ("anthropic/…") o, si no, el que sugiere su nombre.

    Si el nombre tampoco dice nada, es el configurado en `LLM_PROVIDER`.
    """
    prefix, _, name = model.rpartition("/")
    if prefix:
        return prefix
    if name.startswith("claude"):
        return "anthropic"
    if name.startswith(("gpt", "o1", "o3", "o4", "chatgpt", "text-embedding")):
        return "openai"
    return get_settings().llm_provider


def bare_name(model: str) -> str:
    """Un modelo sin el prefijo de su proveedor, como lo nombra la tabla de precios."""
    return model.rpartition("/")[2]


def _target(model: str, provider: str | None = None) -> Target:
    provider = provider or provider_of(model)
    key = get_settings().api_key_for(provider)
    return Target(
        model=f"{provider}/{bare_name(model)}",
        api_key=(key.get_secret_value().strip() or None) if key else None,
    )


def targets_for(model: str) -> list[Target]:
    """Los modelos que se intentan, en orden.

    El de reserva solo respalda al modelo configurado y, si no hay clave para él, se
    deja fuera con un aviso en el log.
    """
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
# Lo que se envía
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
        # Un parámetro que el modelo no conoce se descarta en vez de rechazarse.
        "drop_params": True,
        **({"reasoning_effort": reasoning_effort} if reasoning_effort else {}),
        **({"response_format": response_format} if response_format else {}),
        **({} if temperature is None else {"temperature": temperature}),
        "stream": True,
        "stream_options": {"include_usage": True},
    }


# ---------------------------------------------------------------------------
# Lo que vuelve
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
    """Dejar constancia de una llamada en el log y devolver la misma respuesta."""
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
    """El coste en USD de una respuesta; `None` si el modelo no tiene precio conocido.

    `asked` es el modelo que se pidió: se usa cuando la respuesta no dice cuál la escribió.
    """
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
# La llamada
# ---------------------------------------------------------------------------


def _deltas(chunks: Iterator[Any], model: str) -> CompletionStream:
    """El texto de un stream de LiteLLM; su valor de retorno es la respuesta completa que suma."""
    parts: list[str] = []
    finish_reason, usage = None, None
    for chunk in chunks:
        usage = getattr(chunk, "usage", None) or usage  # llega en un último fragmento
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
    """Un intercambio en streaming: el system prompt y la conversación.

    Entrega el texto según llega y devuelve la `Completion`. El modelo de reserva solo
    entra mientras no se haya escrito nada: media respuesta de un modelo no la
    continúa otro. Si ninguno responde, `LLMServiceError`.
    """
    t0 = time.perf_counter()
    targets, error = targets_for(model), None
    if _has_files(messages):  # un archivo solo existe en el proveedor al que se subió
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
    """La respuesta de un `stream` que nadie necesita ver. Mismos argumentos."""
    deltas = stream(*args, **kwargs)
    while True:
        try:
            next(deltas)
        except StopIteration as done:
            return done.value


# El servicio no lleva la cuenta de lo que sube: el proveedor lo borra al cabo de un día.
FILE_TTL_SECONDS = 86_400


def upload_file(name: str, content: bytes, media_type: str) -> str:
    """Dejar un archivo en la Files API del proveedor configurado y devolver su identificador.

    Si no se puede subir, `LLMServiceError`.
    """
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
    """El vector de un texto y su coste; `None` si no se puede preguntar al modelo de embeddings.

    No poder significa que falta la clave o que la llamada falla, lo que queda en el log.
    """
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
    """Las categorías que un modelo de moderación señala en un texto.

    Ninguna si no se le puede preguntar. Falla en abierto: que la moderación de un
    proveedor esté caída no debe detener el servicio.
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
