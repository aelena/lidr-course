"""Pide al modelo la estimación de una petición.

El prompt lo escribe `app.prompts.loader` con los campos de la petición; la
llamada pasa por `app.services.llm_wrapper`; `app.guardrails` vigila los dos
extremos. Este módulo los une y obliga al modelo a cumplir el contrato: la
respuesta es el JSON de una `Estimation` que encaja con la petición o, si no, se
le dice al modelo qué está mal y se le vuelve a preguntar.

Hay un solo pipeline, `answer_messages`, que comparten la petición suelta
(`stream_estimation`) y los turnos de una conversación. Informa del progreso
mientras el modelo escribe y entrega la estimación cuando ya se sabe que es
buena: un texto que aún puede rechazarse no se enseña nunca.
`generate_estimation` es lo mismo, consumido hasta el final.

Mezcla las dos clases de funciones: `read`, `total`, `_correction` y `_spent` son
puras; las demás leen el reloj, escriben en el log, consultan la cache, anotan el
gasto o llaman al modelo.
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
# Aparece una vez por fase en el JSON que escribe el modelo (dentro de un texto iría escapado).
PHASE_MARK = '"hours"'


@dataclass(frozen=True)
class Progress:
    """Por dónde va el modelo: solo cifras, porque nada de lo escrito se ha comprobado aún."""

    attempt: int
    phases: int


@dataclass(frozen=True)
class Answer:
    """Una estimación buena y lo que ha hecho falta para conseguirla."""

    estimation: Estimation
    completions: tuple[Completion, ...]
    costs: tuple[float | None, ...]
    first_token_ms: int | None
    warnings: tuple[str, ...] = ()  # lo que se le pidió corregir al modelo y no corrigió


@dataclass(frozen=True)
class Reviewing:
    """Hay un borrador entero y lo está leyendo el crítico."""

    round: int


# Lo que entrega un stream: progreso y después el texto. El valor de retorno es el resultado.
Step = Progress | Reviewing | str
Pipeline = Generator[Step, None, dict[str, Any]]


# ---------------------------------------------------------------------------
# Obligar al modelo a cumplir el contrato
# ---------------------------------------------------------------------------


def read(text: str, request: EstimationRequest) -> tuple[Estimation | None, list[str]]:
    """La estimación que ha escrito un modelo, si se puede usar, y todo lo que tiene mal.

    Es `None` cuando no cumple el esquema o tiene un problema que impide usarla. Puede
    haber estimación y problemas a la vez: son los que conviene corregir pero no la
    invalidan.
    """
    # Un modelo sin salida estructurada puede envolver el JSON en un bloque de código.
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
    """Los dos turnos que devuelven al modelo su respuesta junto con lo que tiene mal."""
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
    """Convertir el texto de un modelo en progreso.

    Devuelve la respuesta completa y los milisegundos que tardó en empezar a
    escribir, `None` si no escribió nada.
    """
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
    """Preguntar hasta que la respuesta sea buena: una vez y, como mucho, `LLM_REPAIRS` más.

    Cuando se acaban los intentos, la última respuesta se acepta si se puede usar; si
    no, `LLMServiceError`. Se anota el gasto de todos los intentos.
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
        record_spend(cost, model=completion.model or model)  # las rechazadas también se pagan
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
# El pipeline
# ---------------------------------------------------------------------------


def _result(
    request: EstimationRequest, version: str, estimation: Estimation, model: str, t0: float,
    **metrics: Any,
) -> dict[str, Any]:  # fmt: skip
    """Lo que informa una petición: la estimación, el prompt que la produjo y lo que costó.

    Las métricas que no se pasan valen lo que en una respuesta sin llamar al modelo.
    También las escribe en el log.
    """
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
    """La suma de unos costes; desconocida (`None`) en cuanto lo es uno de ellos."""
    return None if None in costs else round(sum(costs), 8)


def _spent(answer: Answer, searched: tuple[float | None, ...]) -> dict[str, Any]:
    """Las métricas de una respuesta, con todos sus intentos sumados.

    El coste incluye el de la búsqueda en la cache semántica que la precedió.
    """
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
    """Responder al último de unos mensajes.

    La cache exacta se aplica siempre, porque su clave cubre todo el intercambio.
    La semántica solo compara descripciones, así que únicamente sirve para una
    pregunta sin nada delante: `by_meaning` dice si esta lo es.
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

    # Primero lo más barato: una coincidencia exacta es gratis, ni siquiera se mira el presupuesto.
    key = question(*messages)
    if stored := cache.read(key):
        result = reuse(stored, "exact")
        yield result["text"]
        return result

    check_budget()
    moderate(request)  # una pregunta en cache ya pasó por aquí

    # Todo lo que da forma a la respuesta salvo la descripción, que se compara por su significado.
    bucket, found = "", semantic_cache.Lookup()
    if by_meaning:
        user = messages[-1]
        bucket = question({**user, "content": user["content"].replace(request.description, "")})
        found = semantic_cache.lookup(bucket, request.description)
    for cost in found.costs:
        record_spend(cost)
    if found.hit:
        cache.write(key, found.hit.answer)  # la próxima vez, este texto será un acierto exacto
        result = reuse(
            found.hit.answer, "semantic",
            similarity=found.hit.similarity, cost_usd=total(found.costs),
        )  # fmt: skip
        yield result["text"]
        return result

    answer = yield from _ask(request, asked, system, messages, t0)
    model = answer.completions[-1].model or asked  # puede haber respondido el modelo de reserva
    if not answer.warnings:  # una mejorable merece otro intento
        stored = {"estimation": answer.estimation.model_dump(mode="json"), "model": model}
        cache.write(key, stored)
        semantic_cache.store(bucket, request.description, found.vector, stored)
    result = _result(
        request, version, answer.estimation, model, t0, masked=masked, **_spent(answer, found.costs)
    )
    yield result["text"]
    return result


class EstimationStream:
    """El progreso de una estimación y, al final, su texto.

    Una vez iterado hasta el final, `result` contiene el diccionario que devuelve
    `generate_estimation`; antes es `None`.
    """

    def __init__(self, pipeline: Pipeline) -> None:
        self._pipeline = pipeline
        self.result: dict[str, Any] | None = None

    def __iter__(self) -> Iterator[Step]:
        self.result = yield from self._pipeline


def stream_estimation(
    request: EstimationRequest, version: str = DEFAULT_VERSION
) -> EstimationStream:
    """La estimación de una petición en streaming.

    La petición se filtra y el prompt se escribe aquí, así que una petición
    rechazada o una versión desconocida fallan antes de enviar ningún evento. Al
    proveedor no le llega nada hasta que se itera el stream.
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
    """Estimar el proyecto de una petición con la versión indicada del prompt.

    Consume un `stream_estimation` entero y devuelve su resultado: el texto, la
    estimación como datos y las métricas.
    """
    stream = stream_estimation(request, version)
    for _ in stream:
        pass
    return stream.result
