"""La forma común de una métrica: un nombre, una nota, si pasa y por qué."""

from typing import NamedTuple


class MetricResult(NamedTuple):
    """El resultado de una métrica. `details` explica la nota sin volver a los datos."""

    name: str
    score: float
    passed: bool
    details: str


def binary(name: str, passed: bool, details: str) -> MetricResult:
    """El resultado de una métrica que solo puede valer 1 o 0."""
    return MetricResult(name, float(passed), passed, details)
