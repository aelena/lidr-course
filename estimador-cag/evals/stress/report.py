"""Las tablas de `REPORT.md`, calculadas a partir de los CSV de la prueba.

    uv run python -m evals.stress.report   # reescribe las tablas; la lectura no la toca

Cada tabla ocupa el sitio que hay entre `<!-- tabla:nombre -->` y `<!-- /tabla -->`. Así
ninguna cifra de una tabla se copia a mano. Todo es puro menos `main` y `load`.
"""

import csv
import re
from collections.abc import Callable, Iterable, Sequence
from itertools import groupby
from math import ceil
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

from evals.stress.run import in_order
from evals.stress.scenarios import SCENARIOS

FOLDER = Path(__file__).parent
Row = dict[str, Any]

TEXT = {"scenario", "session_id", "cache_hit_kind", "last_resolved_tier", "facts_lost", "old_fact_in", "new_fact_in"}
TOKEN_STEPS = (0, 3000, 4500, 6000, 9000, 14000, 18000)
TURNS = (1, 3, 6, 10, 15, 20)
# Una estimación con fases no cabe en menos tokens: por debajo, el modelo ha dicho que no puede.
EMPTY_TOKENS = 150


# ---------------------------------------------------------------------------
# Núcleo puro
# ---------------------------------------------------------------------------


def percentile(values: Iterable[float], share: float) -> float:
    """El valor que no supera esa parte de los datos: siempre uno que se ha medido."""
    ordered = sorted(values)
    return ordered[max(ceil(share * len(ordered)), 1) - 1]


def mean(values: Iterable[float | None]) -> float | None:
    """La media de los valores que hay; `None` si no hay ninguno."""
    known = [value for value in values if value is not None]
    return fmean(known) if known else None


def number(value: float | None, decimals: int = 0) -> str:
    """Una cifra a la española; una raya si no hay dato."""
    if value is None:
        return "—"
    return f"{value:,.{decimals}f}".translate(str.maketrans(",.", ".,"))


def share(value: float | None) -> str:
    return "—" if value is None else f"{number(100 * value)} %"


def table(heads: Sequence[str], lines: Iterable[Sequence[str]]) -> str:
    """Una tabla de Markdown con la primera columna a la izquierda y las demás a la derecha."""
    rule = ["---", *["---:"] * (len(heads) - 1)]
    return "\n".join(f"| {' | '.join(cells)} |" for cells in (heads, rule, *lines))


def grouped(rows: Iterable[Row], key: Callable[[Row], Any]) -> list[tuple[Any, list[Row]]]:
    """Las filas repartidas por una clave, en el orden de la clave."""
    return [(name, [*group]) for name, group in groupby(sorted(rows, key=key), key)]


def column(rows: Iterable[Row], name: str) -> list[Any]:
    return [row[name] for row in rows]


def summary(rows: Sequence[Row]) -> str:
    """Una fila por escenario y tamaño de adjunto."""
    def key(row: Row) -> tuple[int, int]:
        return list(SCENARIOS).index(row["scenario"]), row["attachment_kb"]

    return table(
        ["Escenario", "KB", "Turnos", "P50 ms", "P95 ms", "Coste USD", "En plazo", "En coste",
         "Cache exacta", "Cache semántica", "Memoria", "Alcanzable"],
        [
            [
                group[0]["scenario"], number(group[0]["attachment_kb"]), number(len(group)),
                number(percentile(column(group, "latency_ms"), 0.5)),
                number(percentile(column(group, "latency_ms"), 0.95)),
                number(sum(column(group, "cost_usd")), 4),
                share(mean(column(group, "latency_budget"))),
                share(mean(column(group, "cost_budget"))),
                share(mean(kind == "exact" for kind in column(group, "cache_hit_kind"))),
                share(mean(kind == "semantic" for kind in column(group, "cache_hit_kind"))),
                share(mean(column(group, "fact_recall"))),
                share(mean(column(group, "reachable_recall"))),
            ]
            for _, group in grouped(rows, key)
        ],
    )  # fmt: skip


def latency_by_tokens(rows: Sequence[Row]) -> str:
    """Lo que tarda un turno según los tokens que lee la estimación."""
    def step(row: Row) -> int:
        return max(start for start in TOKEN_STEPS if start <= row["tokens_in"])

    ends = dict(zip(TOKEN_STEPS, TOKEN_STEPS[1:], strict=False))
    return table(
        ["`tokens_in`", "Turnos", "Estimación P50 ms", "Turno P50 ms", "Turno P95 ms", "Tokens de salida P50", "En plazo"],
        [
            [
                f"{number(start)}–{number(ends[start] - 1)}" if start in ends else f"{number(start)} o más",
                number(len(group)),
                number(percentile(column(group, "estimation_ms"), 0.5)),
                number(percentile(column(group, "latency_ms"), 0.5)),
                number(percentile(column(group, "latency_ms"), 0.95)),
                number(percentile(column(group, "tokens_out"), 0.5)),
                share(mean(column(group, "latency_budget"))),
            ]
            for start, group in grouped(rows, step)
        ],
    )  # fmt: skip


def latency_drivers(rows: Sequence[Row]) -> str:
    """Cuánto tarda la estimación por cada token que lee y por cada uno que escribe.

    Es un ajuste lineal por mínimos cuadrados. Los turnos con correcciones se dejan fuera:
    sus tokens y su tiempo son los de varias llamadas.
    """
    once = [row for row in rows if row["attempts"] == 1]
    read, written, spent = (
        np.array(column(once, name), dtype=float) for name in ("tokens_in", "tokens_out", "estimation_ms")
    )
    (_, per_read, per_written), *_ = np.linalg.lstsq(
        np.column_stack([np.ones(len(once)), read, written]), spent, rcond=None
    )

    def correlation(values: np.ndarray) -> float:
        return float(np.corrcoef(values, spent)[0, 1])

    return table(
        ["", "ms por cada 1.000 tokens", "Correlación con la latencia"],
        [
            ["Tokens que lee", number(1000 * per_read), number(correlation(read), 2)],
            ["Tokens que escribe", number(1000 * per_written), number(correlation(written), 2)],
        ],
    )


def _bare(rows: Iterable[Row]) -> list[Row]:
    return [row for row in rows if row["attachment_kb"] == 0]


def _until(rows: Iterable[Row], turn: int) -> float:
    """Lo que cuesta de media una conversación hasta un turno."""
    whole = [group for _, group in grouped(rows, lambda r: (r["scenario"], r["attachment_kb"], r["repeat"]))]
    return fmean(sum(r["cost_usd"] for r in group if r["turn_index"] <= turn) for group in whole)


def cost_by_turn(rows: Sequence[Row]) -> str:
    """El coste acumulado de una conversación, por escenario sin adjuntos y con el mayor."""
    largest = max(column(rows, "attachment_kb"))
    curves = [[r for r in _bare(rows) if r["scenario"] == name] for name in SCENARIOS]
    curves += [[r for r in rows if r["attachment_kb"] == largest]] if largest else []
    heads = [*SCENARIOS, *([f"los tres, {largest} KB"] if largest else [])]
    return table(
        ["Turno", *heads],
        [[str(turn), *(number(_until(curve, turn), 4) for curve in curves)] for turn in TURNS],
    )


def turn_by_turn(rows: Sequence[Row]) -> str:
    """Cómo es cada turno sin adjuntos: lo que lee, tarda y cuesta."""
    return table(
        ["Turno", "`tokens_in`", "Tokens de salida P50", "Estimación P50 ms", "Hechos y resumen P50 ms",
         "Turno P50 ms", "Turno P95 ms", "Coste USD"],
        [
            [
                str(turn), number(mean(column(group, "tokens_in"))),
                number(percentile(column(group, "tokens_out"), 0.5)),
                number(percentile(column(group, "estimation_ms"), 0.5)),
                number(percentile([r["latency_ms"] - r["estimation_ms"] for r in group], 0.5)),
                number(percentile(column(group, "latency_ms"), 0.5)),
                number(percentile(column(group, "latency_ms"), 0.95)),
                number(mean(column(group, "cost_usd")), 5),
            ]
            for turn, group in grouped(_bare(rows), lambda r: r["turn_index"])
            if turn in TURNS
        ],
    )  # fmt: skip


def memory_by_turn(rows: Sequence[Row]) -> str:
    """Qué se recuerda en cada turno, con todos los tamaños de adjunto."""
    turns = [2, *TURNS[1:]]
    return table(
        ["Turno", "Nombre del proyecto", *(f"Hechos, {name}" for name in SCENARIOS), "Alcanzables"],
        [
            [
                str(turn), share(mean(column(group, "memory_drift"))),
                *(share(mean(r["fact_recall"] for r in group if r["scenario"] == name)) for name in SCENARIOS),
                share(mean(column(group, "reachable_recall"))),
            ]
            for turn, group in grouped(rows, lambda r: r["turn_index"])
            if turn in turns
        ],
    )  # fmt: skip


def lost_facts(rows: Sequence[Row], most: int = 10) -> str:
    """Los hechos que más conversaciones terminan sin recordar."""
    ends = [r for r in rows if r["turn_index"] == max(column(rows, "turn_index"))]
    total = {name: sum(r["scenario"] == name for r in ends) for name in SCENARIOS}
    lost = grouped(
        [{"fact": (r["scenario"], fact)} for r in ends for fact in r["facts_lost"].split("|") if fact],
        lambda r: r["fact"],
    )
    if not lost:
        return "Ninguno, en ninguna conversación."
    ranked = sorted(lost, key=lambda item: -len(item[1]) / total[item[0][0]])[:most]
    return table(
        ["Hecho", "Escenario", "Conversaciones que lo pierden"],
        [[fact, name, f"{len(group)} de {total[name]}"] for (name, fact), group in ranked],
    )


def without_estimation(rows: Sequence[Row]) -> str:
    """Los turnos en los que el servicio respondió bien, pero sin ninguna fase."""
    def key(row: Row) -> tuple[str, int, int]:
        return row["scenario"], row["turn_index"], row["attachment_kb"]

    lines = [
        [name, str(turn), f"{size} KB", f"{empty} de {len(group)}"]
        for (name, turn, size), group in grouped(rows, key)
        if (empty := sum(0 < r["tokens_out"] < EMPTY_TOKENS for r in group))
    ]
    return table(["Escenario", "Turno", "Adjunto", "Sin estimación"], lines) if lines else "Ninguno."


def replaced_facts(rows: Sequence[Row]) -> str:
    """Dónde siguen el hecho antiguo y el que lo sustituye, después del cambio."""
    def where(group: Sequence[Row], label: str, place: str) -> str:
        return share(mean(place in r[f"{label}_fact_in"].split("+") for r in group))

    lines = []
    for scenario in SCENARIOS.values():
        if not scenario.replaced:
            continue
        old, new = scenario.replaced
        for turn in (old.until, old.until + 1, 10, 13, 14, 20):
            group = [r for r in rows if (r["scenario"], r["turn_index"]) == (scenario.name, turn)]
            for label, fact in (("old", old), ("new", new)):
                places = [where(group, label, p) for p in ("technologies", "scope", "anchors", "summary")]
                lines.append([f"{scenario.name}, turno {turn}", fact.text, *places])
    return table(["Momento", "Hecho", "Tecnologías", "Alcance", "Anclas", "Resumen"], lines)


def by_attachment(rows: Sequence[Row]) -> str:
    """La primera estimación según el tamaño del adjunto, y cuánto de él se usa."""
    def seen(group: Sequence[Row], turn: int) -> str:
        return share(mean(r["attachment_recall"] for r in group if r["turn_index"] == turn))

    lines = []
    for size, group in grouped(rows, lambda r: r["attachment_kb"]):
        first = [r for r in group if r["turn_index"] == 1]
        lines.append([
            f"{size} KB", number(mean(column(first, "attachments_total_chars"))),
            number(mean(column(first, "tokens_in"))),
            number(percentile(column(first, "latency_ms"), 0.5)),
            number(percentile(column(first, "latency_ms"), 0.95)),
            number(mean(column(first, "cost_usd")), 5),
            *(seen(group, turn) for turn in (1, 10, 20)),
        ])  # fmt: skip
    return table(
        ["Adjunto", "Caracteres leídos", "`tokens_in`", "P50 ms", "P95 ms", "Coste USD",
         "Requisitos usados, turno 1", "turno 10", "turno 20"],
        lines,
    )  # fmt: skip


def bursts(files: dict[int, Sequence[Row]]) -> str:
    """El mismo primer turno con más o menos conversaciones a la vez."""
    return table(
        ["A la vez", "Turnos", "P50 ms", "P95 ms", "Máximo ms", "Reintentos"],
        [
            [
                str(at_once), number(len(rows)),
                *(number(percentile(column(rows, "client_ms"), p)) for p in (0.5, 0.95, 1)),
                number(sum(column(rows, "failed_tries"))),
            ]
            for at_once, rows in sorted(files.items())
        ],
    )  # fmt: skip


def caches(rows: Sequence[Row]) -> str:
    """Los aciertos de las caches en cada repetición de las mismas conversaciones."""
    return table(
        ["Repetición", "Turnos", "Exacta", "Semántica", "P50 ms", "Coste USD"],
        [
            [
                str(repeat), number(len(group)),
                share(mean(kind == "exact" for kind in column(group, "cache_hit_kind"))),
                share(mean(kind == "semantic" for kind in column(group, "cache_hit_kind"))),
                number(percentile(column(group, "latency_ms"), 0.5)),
                number(sum(column(group, "cost_usd")), 4),
            ]
            for repeat, group in grouped(rows, lambda r: r["repeat"])
        ],
    )  # fmt: skip


def fill(report: str, tables: dict[str, str]) -> str:
    """El informe con cada tabla en su sitio. Un nombre desconocido es un error."""
    return re.sub(
        r"(<!-- tabla:(\w+) -->\n).*?(<!-- /tabla -->)",
        lambda found: f"{found[1]}\n{tables[found[2]]}\n\n{found[3]}",
        report,
        flags=re.DOTALL,
    )


# ---------------------------------------------------------------------------
# Borde impuro
# ---------------------------------------------------------------------------


def load(path: Path) -> list[Row]:
    """Las filas de un CSV, con sus números como números y los huecos como `None`."""
    with path.open(encoding="utf-8", newline="") as file:
        return in_order(
            {
                name: value if name in TEXT else (float(value) if "." in value or "e" in value else int(value)) if value else None
                for name, value in row.items()
            }
            for row in csv.DictReader(file)
        )  # fmt: skip


def main() -> None:
    rows = load(FOLDER / "results.csv")
    burst_files = {int(p.stem.rpartition("-")[2]): load(p) for p in FOLDER.glob("results-burst-*.csv")}
    tables = {
        "resumen": summary(rows),
        "latencia": latency_by_tokens(rows),
        "motores": latency_drivers(rows),
        "coste": cost_by_turn(rows),
        "turnos": turn_by_turn(rows),
        "memoria": memory_by_turn(rows),
        "perdidos": lost_facts(rows),
        "vacios": without_estimation(rows),
        "sustituidos": replaced_facts(rows),
        "adjuntos": by_attachment(rows),
        "rafagas": bursts(burst_files),
        "caches": caches(load(FOLDER / "results-cache.csv")),
    }
    path = FOLDER / "REPORT.md"
    path.write_text(fill(path.read_text(encoding="utf-8"), tables), encoding="utf-8", newline="\n")
    print(f"{len(rows)} turns, {len(tables)} tables in {path}")


if __name__ == "__main__":
    main()
