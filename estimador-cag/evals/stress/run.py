"""Ejecuta la prueba de carga contra la API y deja un CSV con una fila por turno.

    uv run python -m evals.stress.run --http http://127.0.0.1:8000 \\
        --scenarios growing,pivot,contradiction --attachment-sizes 0,5,20,50,100 \\
        --repeats 3 --output evals/stress/results.csv

Sin `--http` usa la aplicación en este mismo proceso, con la configuración de `.env`. En
los dos casos llama al modelo de verdad y cuesta dinero.

Los turnos de una conversación van en orden; las conversaciones, `--concurrency` a la vez.
Todo sale de la respuesta de cada turno: trae las cifras (`observation`) y la conversación
como queda (`session`), así que no hay que leer el log ni preguntar otra vez, y ambas son
del mismo instante.

`row` es puro; hablar con la API y escribir el archivo ocurre en `converse` y `main`.
"""

import argparse
import csv
import json
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from typing import Any, NamedTuple

import httpx

from evals.stress.fixtures.build_pdfs import PLANTED, pdf_of
from evals.stress.metrics import (
    CostBudgetMetric,
    LatencyBudgetMetric,
    MemoryDriftMetric,
    mentions,
)
from evals.stress.scenarios import SCENARIOS, Scenario

URL = "/api/v1/sessions"
TRIES, PAUSE_SECONDS = 3, 5  # un turno que falla se puede repetir: no ha dejado rastro
Client = httpx.Client  # `TestClient` también lo es


class Run(NamedTuple):
    """Una conversación de la prueba."""

    scenario: Scenario
    attachment_kb: int
    repeat: int


class Budgets(NamedTuple):
    """Lo que se admite que tarde y cueste un turno."""

    latency_ms: int
    cost_usd: float


# ---------------------------------------------------------------------------
# Núcleo puro
# ---------------------------------------------------------------------------


def _share(found: Sequence[bool]) -> float | None:
    """Qué parte se ha encontrado; `None` si no había nada que buscar."""
    return round(sum(found) / len(found), 4) if found else None


def row(run: Run, turn: int, body: Mapping[str, Any], budgets: Budgets, **extra: Any) -> dict[str, Any]:
    """La fila de un turno: qué se ejecutó, sus cifras y qué dicen las métricas."""
    seen, snapshot = body["observation"], body["session"]
    expected = run.scenario.expected(turn)
    kept = {
        known.fact.text: MemoryDriftMetric(known.fact.text, also=known.fact.also).evaluate(snapshot)
        for known in expected
    }
    # Un hecho que falta en la memoria aún no se ha perdido si su mensaje sigue en la ventana.
    oldest = turn - snapshot["turns_in_history"] + 1
    reachable = [kept[known.fact.text].passed or known.since >= oldest for known in expected]
    written = json.dumps(body["estimation"], ensure_ascii=False)
    replaced = {
        f"{label}_fact_in": "+".join(
            MemoryDriftMetric(
                fact.text, ("technologies", "scope", "anchors", "summary"), also=fact.also
            ).found_in(snapshot)
        )
        for label, fact in zip(("old", "new"), run.scenario.replaced or (), strict=False)
    }
    # La memoria de un proyecto empieza por su nombre: es el hecho que sigue `memory_drift`.
    name = kept.get(run.scenario.steps[0].facts[0].text)
    return {
        "scenario": run.scenario.name,
        "attachment_kb": run.attachment_kb,
        "repeat": run.repeat,
        **seen,
        **extra,
        "latency_budget": int(LatencyBudgetMetric(budgets.latency_ms).evaluate(seen).passed),
        "cost_budget": int(CostBudgetMetric(budgets.cost_usd).evaluate(seen).passed),
        "memory_drift": None if name is None else int(name.passed),
        "fact_recall": _share([result.passed for result in kept.values()]),
        "reachable_recall": _share(reachable),
        "facts_lost": "|".join(
            known.fact.text for known, found in zip(expected, reachable, strict=True) if not found
        ),
        "attachment_recall": (
            _share([mentions(written, [mark]) for mark in PLANTED.values()])
            if run.attachment_kb
            else None
        ),
        "old_fact_in": "",
        "new_fact_in": "",
        **replaced,
    }


def in_order(rows: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Las filas por conversación y turno, acaben en el orden en que acaben."""
    names = list(SCENARIOS)
    return sorted(
        rows,
        key=lambda r: (names.index(r["scenario"]), r["attachment_kb"], r["repeat"], r["turn_index"]),
    )


# ---------------------------------------------------------------------------
# Borde impuro
# ---------------------------------------------------------------------------


def connect(base_url: str | None, connections: int) -> Client:
    """Un cliente de la API que escucha en `base_url` o, si no se da, de la de este proceso."""
    if base_url:
        limits = httpx.Limits(max_connections=connections)
        return httpx.Client(base_url=base_url, timeout=300, limits=limits)
    from fastapi.testclient import TestClient

    from app.main import app

    return TestClient(app)


def _say(client: Client, run: Run, session_id: str, turn: int) -> tuple[dict[str, Any], int, int]:
    """Enviar un turno. Devuelve la respuesta, los milisegundos vistos desde aquí y los fallos."""
    form = {
        "transcript": run.scenario.steps[turn - 1].message,
        "project_type": run.scenario.project_type,
    }
    files = (
        {"attachments": (f"pliego_{run.attachment_kb}kb.pdf", pdf_of(run.attachment_kb))}
        if run.attachment_kb and turn == 1
        else None
    )
    for failed in range(TRIES):
        t0 = time.perf_counter()
        response = client.post(f"{URL}/{session_id}/estimate", data=form, files=files)
        elapsed = round((time.perf_counter() - t0) * 1000)
        if response.is_success:
            return response.json(), elapsed, failed
        print(f"  {run.scenario.name} {run.attachment_kb} KB turn {turn}: "
              f"{response.status_code} {response.text[:200]}", file=sys.stderr)  # fmt: skip
        if response.status_code < 429:  # repetirlo daría lo mismo
            break
        time.sleep(PAUSE_SECONDS * (failed + 1))
    raise RuntimeError(f"turn {turn} failed with {response.status_code}")


def converse(client: Client, run: Run, turns: int, budgets: Budgets) -> list[dict[str, Any]]:
    """Una conversación de principio a fin. Si un turno falla del todo, valen los anteriores."""
    session_id = client.post(URL).raise_for_status().json()["session_id"]
    rows = []
    for turn in range(1, min(turns, len(run.scenario.steps)) + 1):
        try:
            body, elapsed, failed = _say(client, run, session_id, turn)
        except (RuntimeError, httpx.HTTPError) as error:
            print(f"! {run.scenario.name} {run.attachment_kb} KB #{run.repeat}: {error}", file=sys.stderr)
            break
        rows.append(row(run, turn, body, budgets, client_ms=elapsed, failed_tries=failed))
    return rows


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Escribir las filas en orden, sustituyendo el archivo que hubiera."""
    ordered = in_order(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(ordered[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(ordered)


def _names(text: str) -> list[str]:
    names = text.split(",")
    if unknown := set(names) - set(SCENARIOS):
        raise argparse.ArgumentTypeError(f"unknown scenarios: {', '.join(sorted(unknown))}")
    return names


def _sizes(text: str) -> list[int]:
    return [int(size) for size in text.split(",")]


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stress test of the CAG. Calls the real model.")
    parser.add_argument("--http", metavar="URL", help="a running API; without it, one in this process")
    parser.add_argument("--scenarios", type=_names, default=list(SCENARIOS))
    parser.add_argument("--attachment-sizes", type=_sizes, default=[0, 5, 20, 50, 100], metavar="KB,KB")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--turns", type=int, default=20, help="of each conversation, at most")
    parser.add_argument("--concurrency", type=int, default=6, help="conversations at the same time")
    parser.add_argument("--latency-budget-ms", type=int, default=8000)
    parser.add_argument("--cost-budget-usd", type=float, default=0.002)
    parser.add_argument("--output", type=Path, default=Path("evals/stress/results.csv"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Ejecutar todas las conversaciones. Devuelve 1 si alguna no llegó al final."""
    args = arguments(argv)
    budgets = Budgets(args.latency_budget_ms, args.cost_budget_usd)
    runs = [
        Run(SCENARIOS[name], size, repeat)
        for repeat, size, name in product(
            range(1, args.repeats + 1), args.attachment_sizes, args.scenarios
        )
    ]
    rows, t0 = [], time.perf_counter()
    with (
        connect(args.http, args.concurrency) as client,
        ThreadPoolExecutor(args.concurrency) as pool,
    ):
        waiting = {pool.submit(converse, client, run, args.turns, budgets): run for run in runs}
        for done, future in enumerate(as_completed(waiting), start=1):
            rows += future.result()
            if rows:
                write_csv(args.output, rows)  # tras cada una: si algo se corta, lo hecho queda
            spent = sum(r["cost_usd"] or 0 for r in rows)
            print(f"{done}/{len(runs)} conversations · {len(rows)} turns · {spent:.4f} USD · "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)  # fmt: skip
    wanted = sum(min(args.turns, len(run.scenario.steps)) for run in runs)
    print(f"{len(rows)} of {wanted} turns in {args.output}")
    return int(len(rows) < wanted)


if __name__ == "__main__":
    sys.exit(main())
