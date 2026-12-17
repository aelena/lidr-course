"""Guards on what the model answers, beyond the shape the schema already checks.

`review` compares an estimation with its request. Some of what it finds makes
the answer unusable; the rest is worth asking the model to fix, but if it does
not, an estimation with one phase too many beats no estimation.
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
    """Drop what must not reach the client: detail nobody asked for, and the
    figures of an estimation the model itself does not believe in."""
    e = estimation.at(request.detail_level)
    return e if e.confidence_pct >= LIMITS.estimable_pct else e.model_copy(update={"phases": []})


def review(estimation: Estimation, request: EstimationRequest) -> Review:
    """What is wrong with a settled estimation, given what was asked."""
    return Review(
        list(_blocking(estimation)),
        list(_fixable(estimation, request.detail_level)) if estimation.phases else [],
    )
