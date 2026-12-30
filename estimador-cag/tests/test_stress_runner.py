"""El runner de la prueba de carga, contra la API de verdad y con el modelo simulado."""

import csv
import json

import pytest

from evals.stress import run as runner
from evals.stress.run import Budgets, Run, main, row
from evals.stress.scenarios import CONTRADICTION, GROWING, PIVOT
from tests.conftest import DRAFT, FACTS
from tests.test_conversation import OBSERVED
from tests.test_stress_metrics import snapshot

FLAGS = ["--concurrency", "1", "--attachment-sizes", "0"]


@pytest.fixture
def launch(tmp_path, monkeypatch, capsys):
    """Ejecutar el runner como desde la consola. Devuelve su código de salida y las filas."""
    monkeypatch.setattr(runner, "PAUSE_SECONDS", 0)

    def play(*flags: str) -> tuple[int, list[dict[str, str]]]:
        path = tmp_path / "results.csv"
        code = main([*FLAGS, "--output", str(path), *flags])
        return code, list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []

    return play


def body(turn: int, *, window: int = 6, estimation: dict = DRAFT, **memory) -> dict:
    """La respuesta de un turno, con la memoria que se indique."""
    return {
        "observation": {"turn_index": turn, "latency_ms": 5000, "cost_usd": 0.001},
        "session": snapshot(**memory) | {"turns_in_history": min(turn, window)},
        "estimation": estimation,
    }


def test_there_is_a_row_per_turn_with_its_figures_and_its_metrics(launch, model):
    code, rows = launch("--scenarios", "pivot,growing", "--turns", "2", "--repeats", "2")

    assert code == 0 and len(rows) == 8
    assert [(r["scenario"], r["repeat"], r["turn_index"]) for r in rows[:5]] == [
        ("growing", "1", "1"), ("growing", "1", "2"), ("growing", "2", "1"), ("growing", "2", "2"),
        ("pivot", "1", "1"),
    ]  # fmt: skip
    assert OBSERVED | {"latency_budget", "cost_budget", "memory_drift", "fact_recall"} <= set(rows[0])
    assert "Helios" in model.calls[0]["messages"][-1]["content"]  # se ejecutan en el orden pedido


def test_the_attachment_goes_once_and_counts_in_every_turn(launch, model):
    _, rows = launch(
        "--attachment-sizes", "5", "--scenarios", "growing", "--turns", "2", "--repeats", "1"
    )

    assert [r["attachments_total_chars"] for r in rows] == ["5272", "5272"]
    assert [r["attachment_recall"] for r in rows] == ["0.0", "0.0"]


def test_a_turn_that_fails_is_tried_again_and_counted(launch, model):
    model.answers = ["nada", "nada", "nada", json.dumps(DRAFT)]
    code, rows = launch("--scenarios", "growing", "--turns", "1", "--repeats", "1")

    assert code == 0 and rows[0]["failed_tries"] == "1"


def test_a_conversation_that_cannot_go_on_keeps_what_it_had_and_is_reported(launch, model):
    model.answers = [json.dumps(DRAFT), "nada"]
    code, rows = launch("--scenarios", "growing", "--turns", "3", "--repeats", "1")

    assert code == 1 and [r["turn_index"] for r in rows] == ["1"]


def test_an_unknown_scenario_is_refused():
    with pytest.raises(SystemExit):
        main(["--scenarios", "growing,nope"])


# --- la fila -----------------------------------------------------------------------------


def scored(scenario, turn: int, budgets=Budgets(8000, 0.002), kb: int = 0, **memory) -> dict:
    return row(Run(scenario, kb, 1), turn, body(turn, **memory), budgets)


def test_the_first_turn_has_nothing_to_remember():
    first = scored(GROWING, 1)

    assert (first["memory_drift"], first["fact_recall"], first["facts_lost"]) == (None, None, "")


def test_a_fact_still_in_the_window_is_missing_from_the_memory_but_not_lost():
    third = scored(GROWING, 3, name="Nimbus")

    assert (third["memory_drift"], third["fact_recall"], third["reachable_recall"]) == (1, 0.5, 1.0)


def test_a_fact_out_of_the_window_and_of_the_memory_is_lost():
    # La ventana del turno 8 empieza en el 3: los hechos del 1 y el 2 solo viven en la memoria.
    eighth = scored(GROWING, 8, technologies=["Okta"])

    assert eighth["memory_drift"] == 0 and eighth["facts_lost"] == "Nimbus"


def test_the_budgets_are_scored_per_turn():
    tight = scored(GROWING, 2, budgets=Budgets(4999, 0.001))

    assert (tight["latency_budget"], tight["cost_budget"]) == (0, 1)


def test_where_a_replaced_fact_and_the_new_one_live():
    ninth = scored(
        CONTRADICTION, 9, anchors=["El presupuesto está cerrado en 30.000 euros."],
        summary="De 30.000 a 80.000 euros.",
    )  # fmt: skip

    assert (ninth["old_fact_in"], ninth["new_fact_in"]) == ("anchors+summary", "summary")
    assert scored(PIVOT, 6, technologies=["Flutter"])["old_fact_in"] == ""


def test_the_attachment_is_recalled_from_the_estimation():
    phases = [{**DRAFT["phases"][0], "name": "Integración con Tarsis"}, *DRAFT["phases"][1:]]

    assert scored(GROWING, 1, kb=5, estimation=DRAFT | {"phases": phases})["attachment_recall"] == 0.2


def test_the_memory_of_a_real_conversation_is_what_is_scored(launch, model):
    model.facts = [json.dumps(FACTS | {"project_name": "Nimbus"})]
    _, rows = launch("--scenarios", "growing", "--turns", "2", "--repeats", "1")

    assert (rows[1]["memory_drift"], rows[1]["fact_recall"]) == ("1", "1.0")
