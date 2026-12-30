"""Escribe una estimación en Markdown, con el formato y el detalle que pide la petición.

El formato era antes una instrucción que el modelo seguía casi siempre. Ahora el
modelo solo rellena los datos, y los mismos datos se leen siempre igual.

Todo el módulo es puro: funciones de sus argumentos, sin E/S.
"""

from collections.abc import Callable, Iterable

from app.schemas.estimation import DetailLevel, EstimationRequest, OutputFormat
from app.schemas.result import Estimation, Phase

LABELS = {
    "es": {
        "estimation": "Estimación", "phase": "Fase", "hours": "Horas", "cost": "Coste",
        "total": "Total", "total_hours": "Total estimado", "total_cost": "Coste total",
        "vat": "sin IVA", "team": "Equipo recomendado", "duration": "Duración estimada",
        "weeks": "semanas", "confidence": "Confianza", "caveat": "A tener en cuenta",
        "assumptions": "Supuestos", "risks": "Riesgos", "mitigation": "Mitigación",
        "covers": "Qué cubre cada fase",
        "none": "No se puede estimar el proyecto con esta descripción.",
    },
    "en": {
        "estimation": "Estimation", "phase": "Phase", "hours": "Hours", "cost": "Cost",
        "total": "Total", "total_hours": "Total hours", "total_cost": "Total cost",
        "vat": "excluding VAT", "team": "Recommended team", "duration": "Estimated duration",
        "weeks": "weeks", "confidence": "Confidence", "caveat": "Bear in mind",
        "assumptions": "Assumptions", "risks": "Risks", "mitigation": "Mitigation",
        "covers": "What each phase covers",
        "none": "The project cannot be estimated from this description.",
    },
}  # fmt: skip


def thousands(number: int) -> str:
    """Un número con separador de miles a la española: 10.925."""
    return f"{number:,}".replace(",", ".")


def _figures(hours: int, cost: int, t: dict[str, str], separator: str = " · ") -> str:
    return f"{hours} {t['hours'].lower()}{separator}{thousands(cost)} EUR"


def _cell(text: str) -> str:
    """Un texto que no puede salirse de su celda de la tabla."""
    return " ".join(text.split()).replace("|", r"\|")


def _bullets(items: Iterable[tuple[str, str]]) -> str:
    return "\n".join(f"- **{label}:** {text}" for label, text in items)


def _explained(phase: Phase, t: dict[str, str]) -> str:
    """Lo que cubre una fase y, si los hay, los supuestos en los que se apoya."""
    assumptions = f" {t['assumptions']}: {'; '.join(a.rstrip('.') for a in phase.assumptions)}."
    return phase.covers + (assumptions if phase.assumptions else "")


def _duration(e: Estimation, t: dict[str, str]) -> str:
    weeks = e.weeks_min if e.weeks_min == e.weeks_max else f"{e.weeks_min}-{e.weeks_max}"
    return f"{weeks} {t['weeks']}"


def _facts(e: Estimation, t: dict[str, str]) -> list[tuple[str, str]]:
    return [
        (t["team"], e.team),
        (t["duration"], _duration(e, t)),
        (t["confidence"], f"{e.confidence_pct} %"),
        (t["caveat"], e.caveat),
    ]


def _risks(e: Estimation, t: dict[str, str]) -> list[str]:
    lines = (f"- {r.risk} **{t['mitigation']}:** {r.mitigation}" for r in e.risks)
    return [f"### {t['risks']}", "\n".join(lines)] if e.risks else []


def _phases_table(e: Estimation, t: dict[str, str], explain: bool) -> list[str]:
    rows = [
        f"| {t['phase']} | {t['hours']} | {t['cost']} (EUR) |",
        "|---|---:|---:|",
        *(f"| {_cell(p.name)} | {p.hours} | {thousands(p.cost_eur)} |" for p in e.phases),
        f"| **{t['total']}** | **{e.total_hours}** | **{thousands(e.total_cost_eur)}** |",
    ]
    # Con un título propio: dos listas seguidas se leerían como una sola.
    notes = [f"### {t['covers']}", _bullets((p.name, _explained(p, t)) for p in e.phases)]
    return ["\n".join(rows), _bullets(_facts(e, t)), *(notes if explain else []), *_risks(e, t)]


def _line_items(e: Estimation, t: dict[str, str], explain: bool) -> list[str]:
    items = (
        f"{number}. {p.name}: {_figures(p.hours, p.cost_eur, t)}"
        + (f". {_explained(p, t)}" if explain else "")
        for number, p in enumerate(e.phases, start=1)
    )
    totals = [
        (t["total_hours"], f"{e.total_hours} {t['hours'].lower()}"),
        (t["total_cost"], f"{thousands(e.total_cost_eur)} EUR ({t['vat']})"),
    ]
    return ["\n".join(items), _bullets(totals + _facts(e, t)), *_risks(e, t)]


def _narrative(e: Estimation, t: dict[str, str], explain: bool) -> list[str]:
    return [
        f"**{t['total']}: {_figures(e.total_hours, e.total_cost_eur, t)} ({t['vat']}).**",
        *(
            f"**{p.name}** ({_figures(p.hours, p.cost_eur, t, ', ')})."
            + (f" {_explained(p, t)}" if explain else "")
            for p in e.phases
        ),
        " ".join(f"{label}: {text.rstrip('.')}." for label, text in _facts(e, t)),
        *(f"{r.risk} {t['mitigation']}: {r.mitigation}" for r in e.risks),
    ]


LAYOUTS: dict[OutputFormat, Callable[[Estimation, dict[str, str], bool], list[str]]] = {
    OutputFormat.PHASES_TABLE: _phases_table,
    OutputFormat.LINE_ITEMS: _line_items,
    OutputFormat.NARRATIVE: _narrative,
}


def render(estimation: Estimation, request: EstimationRequest) -> str:
    """La estimación, como la petición ha pedido leerla.

    Si no tiene fases, el texto dice que no se puede estimar y añade su advertencia.
    """
    e, t = estimation.at(request.detail_level), LABELS[estimation.language]
    body = (
        LAYOUTS[request.output_format](e, t, request.detail_level != DetailLevel.SUMMARY)
        if e.phases
        else [f"**{t['none']}** {e.caveat}"]
    )
    return "\n\n".join([f"## {t['estimation']}: {e.title}", *body])
