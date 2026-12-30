"""Las tres métricas de la prueba de carga. Todas son puras y deterministas.

Están aquí y no en `evals/metrics.py` porque no puntúan una estimación: leen las cifras de
un turno (`observation`) y la foto de una conversación (`session`), tal como las da la API.
De allí solo toman la forma del resultado.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from evals.metrics import MetricResult, binary

PLACES = ("summary", "anchors", "metadata")


def _texts(snapshot: Mapping[str, Any]) -> dict[str, str]:
    """Los textos de una conversación en los que puede sobrevivir un hecho, por su sitio."""
    facts = snapshot["project_metadata"]
    technologies = "\n".join(facts["mentioned_technologies"])
    scope = facts["agreed_scope"] or ""
    return {
        "summary": snapshot["summary"] or "",
        "anchors": "\n".join(snapshot["agreements"]),
        "metadata": "\n".join([facts["project_name"] or "", technologies, scope]),
        # Partes de `metadata`, para preguntar por una sola.
        "technologies": technologies,
        "scope": scope,
    }


def mentions(text: str, spellings: Iterable[str]) -> bool:
    """Si un texto nombra algo con alguna de sus grafías, sin distinguir mayúsculas.

    Busca palabras enteras: "WhatsApp" no es una mención de "SAP".
    """
    return any(
        re.search(rf"(?<!\w){re.escape(spelling)}(?!\w)", text, re.IGNORECASE)
        for spelling in spellings
    )


class LatencyBudgetMetric:
    """1 si el turno no tardó más de `budget_ms`; 0 si se pasó."""

    name = "latency_budget"

    def __init__(self, budget_ms: int) -> None:
        self.budget_ms = budget_ms

    def evaluate(self, observation: Mapping[str, Any]) -> MetricResult:
        spent = observation["latency_ms"]
        return binary(self.name, spent <= self.budget_ms, f"{spent} ms of {self.budget_ms} ms")


class CostBudgetMetric:
    """1 si el turno no costó más de `budget_usd`; 0 si se pasó o no se sabe lo que costó."""

    name = "cost_budget"

    def __init__(self, budget_usd: float) -> None:
        self.budget_usd = budget_usd

    def evaluate(self, observation: Mapping[str, Any]) -> MetricResult:
        spent = observation["cost_usd"]
        if spent is None:
            return binary(self.name, False, "unknown cost: the model has no price")
        return binary(
            self.name, spent <= self.budget_usd, f"{spent:.6f} USD of {self.budget_usd:.6f} USD"
        )


class MemoryDriftMetric:
    """1 si un hecho de un turno anterior sigue en la memoria; 0 si se ha perdido.

    `where` son los sitios en los que vale encontrarlo: `summary`, `anchors`, `metadata` o
    una parte de esta, `technologies` o `scope`. `also` son otras formas de escribirlo
    ("80k" por "80.000").

    No mira la ventana: un hecho que falta aquí todavía puede viajar en su mensaje original.
    """

    name = "memory_drift"

    def __init__(
        self, fact: str, where: Sequence[str] = PLACES, *, also: Sequence[str] = ()
    ) -> None:
        self.fact, self.where, self.spellings = fact, tuple(where), (fact, *also)

    def found_in(self, snapshot: Mapping[str, Any]) -> list[str]:
        """Los sitios de `where` en los que aparece el hecho."""
        texts = _texts(snapshot)
        return [place for place in self.where if mentions(texts[place], self.spellings)]

    def evaluate(self, snapshot: Mapping[str, Any]) -> MetricResult:
        found = self.found_in(snapshot)
        return binary(
            self.name, bool(found),
            f"'{self.fact}' " + (f"in {', '.join(found)}" if found else "nowhere"),
        )  # fmt: skip
