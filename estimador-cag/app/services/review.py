"""El bucle Actor-Critic-Boss: escribir, criticar, decidir y, si hace falta, repetir.

    actor ──▶ crítico ──▶ boss ──▶ accept      se devuelve el borrador
      ▲                    │  └──▶ synthesize  el mejor, con menos confianza y avisos
      └──── iterate ───────┘

Aquí solo está el orden de los efectos. Qué se decide y qué se le dice al actor son
funciones puras de `app/boss.py`, y el actor y el crítico llegan como argumentos: el
bucle no sabe qué modelo hay detrás de cada uno y se prueba con dos funciones.
"""

import time
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from typing import Any

import structlog

from app import boss
from app.render import render
from app.schemas.estimation import EstimationRequest
from app.schemas.result import Estimation
from app.schemas.review import Audit, Decision, Issue, ReviewTrace, Round
from app.services.budget import BudgetExceededError
from app.services.llm_service import Pipeline, Progress, Reviewing, total
from app.services.llm_wrapper import LLMServiceError, Message

log = structlog.get_logger()

# El actor recibe los mensajes que se añaden a la pregunta: ninguno en la primera ronda.
Actor = Callable[[Sequence[Message]], Pipeline]
Critic = Callable[[Estimation], tuple[Audit | None, float | None]]


@dataclass(frozen=True)
class Draft:
    """Un borrador del actor, sus defectos (`None` si no se pudo revisar) y qué se decidió."""

    result: dict[str, Any]
    issues: list[Issue] | None
    review_cost: float | None
    decision: Decision

    @property
    def estimation(self) -> Estimation:
        return self.result["estimation"]


# ---------------------------------------------------------------------------
# Núcleo puro
# ---------------------------------------------------------------------------


def _returned(draft: Draft) -> list[Message]:
    """Los dos mensajes que devuelven un borrador al actor con sus defectos."""
    return [
        {"role": "assistant", "content": draft.estimation.as_written()},
        {"role": "user", "content": boss.feedback(draft.issues)},
    ]


def settled(drafts: Sequence[Draft]) -> tuple[int, Decision]:
    """Qué borrador se devuelve y con qué decisión.

    Un último "iterate" es un bucle que se cortó antes de tiempo: se trata como el que ha
    agotado sus rondas.
    """
    last = drafts[-1].decision
    if last in ("accept", "unreviewed"):
        return len(drafts) - 1, last
    return boss.best([draft.issues for draft in drafts]), "synthesize"


def outcome(drafts: Sequence[Draft], request: EstimationRequest, latency_ms: int) -> dict[str, Any]:
    """El resultado de una revisión: el borrador elegido, con lo que han costado todos."""
    place, decision = settled(drafts)
    chosen, results = drafts[place], [draft.result for draft in drafts]
    doubted = decision == "synthesize"
    estimation = boss.doubted(chosen.estimation) if doubted else chosen.estimation
    return chosen.result | {
        "estimation": estimation,
        "text": render(estimation, request),
        "warnings": chosen.result["warnings"] + (boss.reservations(chosen.issues) if doubted else []),
        **{
            key: sum(result[key] for result in results)
            for key in ("attempts", "input_tokens", "output_tokens")
        },
        "first_token_ms": results[0]["first_token_ms"],
        "latency_ms": latency_ms,
        "cost_usd": total(
            (*(result["cost_usd"] for result in results), *(draft.review_cost for draft in drafts))
        ),
        "review": ReviewTrace(
            decision=decision,
            chosen_round=place + 1,
            rounds=[
                Round(
                    decision=draft.decision,
                    total_hours=draft.estimation.total_hours,
                    issues=draft.issues,
                )
                for draft in drafts
            ],
        ),
    }


# ---------------------------------------------------------------------------
# Borde impuro
# ---------------------------------------------------------------------------


def _unseen(pipeline: Pipeline) -> Generator[Progress, None, dict[str, Any]]:
    """Un borrador del actor sin su texto: no se enseña lo que aún puede rechazarse."""
    while True:
        try:
            step = next(pipeline)
        except StopIteration as done:
            return done.value
        if isinstance(step, Progress):
            yield step


def reviewed(request: EstimationRequest, actor: Actor, critic: Critic, rounds: int) -> Pipeline:
    """Estimar con revisión: hasta `rounds` borradores, cada uno con su revisión.

    Un fallo en el primer borrador es un fallo de la petición. En los siguientes ya hay
    algo que devolver, así que un proveedor caído o un presupuesto agotado solo terminan
    el bucle.
    """
    t0 = time.perf_counter()
    drafts: tuple[Draft, ...] = ()
    for left in reversed(range(rounds)):
        try:
            result = yield from _unseen(actor(_returned(drafts[-1]) if drafts else ()))
        except (LLMServiceError, BudgetExceededError) as error:
            if not drafts:
                raise
            log.warning("review_cut_short", rounds=len(drafts), error=str(error))
            break
        yield Reviewing(len(drafts) + 1)
        audit, cost = critic(result["estimation"])
        issues = None if audit is None else boss.issues_in(audit, result["estimation"])
        decision = boss.decide(issues, left)
        drafts = (*drafts, Draft(result, issues, cost, decision))
        log.info(
            "review_round",
            round=len(drafts),
            decision=decision,
            issues=None if issues is None else [f"{i.severity}:{i.category}" for i in issues],
        )
        if decision != "iterate":
            break
    final = outcome(drafts, request, round((time.perf_counter() - t0) * 1000))
    yield final["text"]
    return final
