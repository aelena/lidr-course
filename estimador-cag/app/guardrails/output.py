"""Guardrails sobre lo que responde el modelo, más allá de la forma que ya comprueba el schema.

`review` compara una estimación con su petición. Parte de lo que encuentra hace
que la respuesta no sirva; el resto merece pedir al modelo que lo corrija pero, si
no lo hace, una estimación con una fase de más es mejor que ninguna.

Todo el módulo es puro: dice qué está mal, y quien lo llama decide si vuelve a
preguntar.
"""

from collections import Counter
from collections.abc import Iterator
from typing import NamedTuple

from app.guardrails.input import PROMPT_TAG
from app.schemas.estimation import DetailLevel, EstimationRequest
from app.schemas.result import LIMITS, Estimation


class Review(NamedTuple):
    blocking: list[str]
    fixable: list[str]


def _blocking(e: Estimation) -> Iterator[str]:
    if tag := PROMPT_TAG.search(e.as_written()):
        yield f"answer: it contains {tag[0]}, which is part of your instructions"
    if not e.phases and e.confidence_pct >= LIMITS.estimable_pct:
        yield (
            f"phases: there are none, but confidence_pct is {e.confidence_pct}; "
            f"estimate the project or lower it below {LIMITS.estimable_pct}"
        )


def _fixable(e: Estimation, level: DetailLevel) -> Iterator[str]:
    if repeated := [n for n, times in Counter(p.name.casefold() for p in e.phases).items() if times > 1]:
        yield f"phases: repeated names: {', '.join(repeated)}"
    if level == DetailLevel.SUMMARY and len(e.phases) > LIMITS.summary_phases:
        yield f"phases: there are {len(e.phases)} and the limit is {LIMITS.summary_phases}; group them"
    if level == DetailLevel.DETAILED and (bare := [p.name for p in e.phases if not p.assumptions]):
        yield f"phases: without assumptions: {', '.join(bare)}"
    if level == DetailLevel.DETAILED and len(e.risks) < LIMITS.detailed_risks:
        yield f"risks: there are {len(e.risks)} and at least {LIMITS.detailed_risks} are needed"


def settle(estimation: Estimation, request: EstimationRequest) -> Estimation:
    """Quitar lo que no debe llegar al cliente: el detalle que nadie pidió y las cifras
    de una estimación en la que no cree ni el propio modelo."""
    e = estimation.at(request.detail_level)
    return e if e.confidence_pct >= LIMITS.estimable_pct else e.model_copy(update={"phases": []})


def review(estimation: Estimation, request: EstimationRequest) -> Review:
    """Qué está mal en una estimación ya pasada por `settle`, según lo que se pidió."""
    return Review(
        list(_blocking(estimation)),
        list(_fixable(estimation, request.detail_level)) if estimation.phases else [],
    )
