"""El boss del patrón Actor-Critic-Boss: qué está mal y qué se hace con ello.

Tres papeles, separados para que cada uno se pueda sustituir y auditar:

- el **actor** escribe la estimación (`answer_messages`, el pipeline de siempre);
- el **crítico** la coteja con lo que pidió el cliente (`app/services/critic.py`);
- el **boss** deduce los defectos del cotejo y decide: aceptarla, devolverla al actor o
  quedarse con el mejor borrador y reconocer lo que queda abierto.

El boss no llama a ningún modelo: son las funciones puras de este módulo, así que el
mismo cotejo lleva siempre a la misma decisión. El bucle que pone en marcha a los otros
dos está en `app/services/review.py`.
"""

from collections import Counter
from collections.abc import Iterator, Sequence

from app.schemas.result import LIMITS, Estimation
from app.schemas.review import Audit, Decision, Issue

SEVERITIES = ("critical", "major", "minor")

# Las horas de una fase son un defecto si no llegan a la mitad o pasan del doble de lo
# normal: por debajo de eso, dos profesionales tampoco coinciden.
HOURS_FACTOR = 2
# Parte del total a partir de la cual una fase es un cajón de sastre, si hay otras.
LARGEST_SHARE, FEWEST_PHASES = 0.7, 3


# ---------------------------------------------------------------------------
# Qué está mal
# ---------------------------------------------------------------------------


def _missing(audit: Audit) -> Iterator[Issue]:
    """Lo que se pidió y nadie cubre; si es más de la mitad, es otro proyecto."""
    missing = [r.asked for r in audit.requirements if not r.covered_by.strip()]
    severity = "critical" if 2 * len(missing) > len(audit.requirements) else "major"
    for asked in missing:
        yield Issue(
            category="missing_work", severity=severity, field="phases",
            problem=f'No phase covers what the client asked for: "{asked}".',
        )  # fmt: skip


def _phase_by_phase(audit: Audit, estimation: Estimation) -> Iterator[Issue]:
    phases = dict(enumerate(estimation.phases))
    for check in audit.phases:
        if not (phase := phases.get(check.phase)):  # un número que no existe
            continue
        if not check.answers_to.strip():
            yield Issue(
                category="unrequested_work", severity="major", field=f"phases[{check.phase}]",
                problem=f'Nothing the client said asks for "{phase.name}".',
            )  # fmt: skip
        low, high = sorted((check.usual_hours_min, check.usual_hours_max))
        if high < 1:  # no ha dado horas: suele ser porque nadie pidió la fase
            continue
        if not low / HOURS_FACTOR <= phase.hours <= high * HOURS_FACTOR:
            yield Issue(
                category="unrealistic_hours", severity="major", field=f"phases[{check.phase}].hours",
                problem=f'"{phase.name}" has {phase.hours} hours and {low}-{high} would be usual.',
            )  # fmt: skip


def _imbalance(estimation: Estimation) -> Iterator[Issue]:
    """Una fase que se lleva casi todo. No necesita al crítico: es una división."""
    if len(estimation.phases) < FEWEST_PHASES:
        return
    for place, phase in enumerate(estimation.phases):
        if (share := phase.hours / estimation.total_hours) > LARGEST_SHARE:
            yield Issue(
                category="phase_imbalance", severity="major", field=f"phases[{place}]",
                problem=f'"{phase.name}" takes {share:.0%} of the hours: split it.',
            )  # fmt: skip


def issues_in(audit: Audit, estimation: Estimation) -> list[Issue]:
    """Los defectos de una estimación, según el cotejo del crítico y sus propias cifras."""
    return [*_missing(audit), *_phase_by_phase(audit, estimation), *_imbalance(estimation)]


# ---------------------------------------------------------------------------
# Qué se hace con ello
# ---------------------------------------------------------------------------


def blocking(issues: Sequence[Issue]) -> list[Issue]:
    """Los defectos por los que merece la pena pagar otro borrador; los menores no lo son."""
    return [issue for issue in issues if issue.severity != "minor"]


def decide(issues: Sequence[Issue] | None, rounds_left: int) -> Decision:
    """Qué hacer con un borrador. `None` es que no se ha podido preguntar al crítico."""
    if issues is None:
        return "unreviewed"
    if not blocking(issues):
        return "accept"
    return "iterate" if rounds_left > 0 else "synthesize"


def _weight(issues: Sequence[Issue]) -> tuple[int, ...]:
    """Cuántos defectos hay de cada gravedad, de la peor a la más leve."""
    found = Counter(issue.severity for issue in issues)
    return tuple(found[severity] for severity in SEVERITIES)


def best(rounds: Sequence[Sequence[Issue]]) -> int:
    """El índice del borrador con defectos menos graves; a igualdad, el último.

    No siempre es el último a secas: al corregir un defecto, el actor puede traer otro peor.
    """
    return min(range(len(rounds)), key=lambda n: (_weight(rounds[n]), -n))


def feedback(issues: Sequence[Issue]) -> str:
    """El mensaje que devuelve un borrador al actor con lo que tiene que corregir."""
    listed = "\n".join(f"- {issue.field}: {issue.problem}" for issue in blocking(issues))
    return (
        "An independent reviewer found these defects in that estimation:\n"
        f"{listed}\n"
        "Return the whole JSON object again with the defects that are real corrected and the rest "
        "unchanged. The request and the conversation outrank the reviewer: if a defect "
        "contradicts them, leave that part as it was."
    )


def doubted(estimation: Estimation) -> Estimation:
    """Una estimación con defectos sin corregir: la misma, con la mitad de confianza.

    No baja del umbral por debajo del cual una estimación no enseña cifras: es el mejor
    borrador que hay, y ocultarlo ayudaría menos que darlo con sus reservas.
    """
    halved = max(LIMITS.estimable_pct, estimation.confidence_pct // 2)
    return estimation.model_copy(
        update={"confidence_pct": min(estimation.confidence_pct, halved)}
    )


def reservations(issues: Sequence[Issue]) -> list[str]:
    """Los defectos serios que quedan abiertos, como avisos para quien pidió la estimación."""
    return [f"{issue.field}: {issue.problem}" for issue in blocking(issues)]
