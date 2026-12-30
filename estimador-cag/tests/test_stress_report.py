"""Las tablas del informe de la prueba de carga, con filas hechas a mano."""

import pytest

from evals.stress.report import (
    bursts,
    caches,
    cost_by_turn,
    fill,
    latency_by_tokens,
    latency_drivers,
    load,
    lost_facts,
    memory_by_turn,
    number,
    percentile,
    replaced_facts,
    summary,
    without_estimation,
)
from evals.stress.run import Run, write_csv
from evals.stress.scenarios import SCENARIOS


def line(turn: int = 1, scenario: str = "growing", **changed) -> dict:
    """La fila de un turno; un test nombra solo lo que mira."""
    return {
        "scenario": scenario, "attachment_kb": 0, "repeat": 1, "turn_index": turn,
        "session_id": "s", "tokens_in": 2500, "tokens_out": 200, "cost_usd": 0.001,
        "latency_ms": 6000, "estimation_ms": 4000, "attempts": 1, "client_ms": 6010, "failed_tries": 0,
        "summary_chars": 0, "cache_hit_kind": "none", "last_resolved_tier": "default",
        "latency_budget": 1, "cost_budget": 1, "memory_drift": 1, "fact_recall": 1.0,
        "reachable_recall": 1.0, "attachment_recall": None, "attachments_total_chars": 0,
        "facts_lost": "", "old_fact_in": "", "new_fact_in": "",
    } | changed  # fmt: skip


def cells(table: str, start: str) -> list[str]:
    """Las celdas de la fila que empieza por un texto."""
    (found,) = [row for row in table.splitlines() if row.startswith(f"| {start} |")]
    return [cell.strip() for cell in found.strip("|").split("|")][1:]


@pytest.mark.parametrize(("share", "value"), [(0.5, 20), (0.95, 40), (1, 40), (0, 10)])
def test_a_percentile_is_a_value_that_was_measured(share, value):
    assert percentile([40, 10, 30, 20], share) == value


@pytest.mark.parametrize(
    ("value", "decimals", "text"), [(12345, 0, "12.345"), (0.00123, 4, "0,0012"), (None, 0, "—")]
)
def test_numbers_are_written_the_spanish_way(value, decimals, text):
    assert number(value, decimals) == text


def test_the_summary_has_a_row_per_scenario_and_size():
    rows = [line(1), line(2, latency_ms=9000, latency_budget=0, fact_recall=0.5), line(1, attachment_kb=5)]

    text = summary(rows)
    assert text.count("| growing |") == 2
    assert "| growing | 0 | 2 | 6.000 | 9.000 | 0,0020 | 50 % | 100 % | 0 % | 0 % | 75 % | 100 % |" in text


def test_the_cost_adds_up_turn_after_turn_and_averages_the_conversations():
    rows = [
        line(turn, name, repeat=repeat, cost_usd=0.001 * repeat)
        for name in SCENARIOS for repeat in (1, 3) for turn in range(1, 21)
    ]  # fmt: skip

    table = cost_by_turn(rows)
    assert cells(table, "1")[0] == "0,0020" and cells(table, "10")[0] == "0,0200"


def test_the_turns_are_grouped_by_what_the_model_read():
    table = latency_by_tokens([line(tokens_in=2999), line(tokens_in=3000), line(tokens_in=20000)])

    assert [cells(table, start)[0] for start in ("0–2.999", "3.000–4.499", "18.000 o más")] == ["1"] * 3


def test_what_the_model_writes_and_what_it_reads_are_told_apart():
    rows = [
        line(tokens_in=read, tokens_out=written, estimation_ms=500 + read // 100 + 20 * written)
        for read in (1000, 5000, 9000) for written in (100, 300)
    ]  # fmt: skip
    corrected = line(attempts=3, tokens_in=9000, tokens_out=100, estimation_ms=60_000)

    table = latency_drivers([*rows, corrected])
    assert cells(table, "Tokens que lee")[0] == "10"
    assert cells(table, "Tokens que escribe")[0] == "20.000"


def test_the_first_turn_does_not_count_as_a_memory_without_loss():
    rows = [line(2, name, memory_drift=drift) for name, drift in zip(SCENARIOS, (1, 1, 0), strict=True)]

    assert cells(memory_by_turn([line(1, memory_drift=None), *rows]), "2")[0] == "67 %"


def test_a_lost_fact_is_counted_at_the_end_of_each_conversation():
    rows = [line(19, facts_lost="CSV"), line(20, facts_lost="CSV|OCR"), line(20, repeat=2, facts_lost="CSV")]

    assert cells(lost_facts(rows), "CSV") == ["growing", "2 de 2"]
    assert cells(lost_facts(rows), "OCR") == ["growing", "1 de 2"]
    assert lost_facts([line(20)]) == "Ninguno, en ninguna conversación."


def test_an_answer_without_phases_is_told_from_one_served_by_a_cache():
    rows = [line(14, tokens_out=72), line(14, repeat=2), line(15, tokens_out=0, cache_hit_kind="exact")]

    assert cells(without_estimation(rows), "growing") == ["14", "0 KB", "1 de 2"]
    assert without_estimation([line()]) == "Ninguno."


def test_where_the_old_budget_and_the_new_one_are():
    rows = [
        line(turn, name, old_fact_in="anchors+summary", new_fact_in="scope")
        for name in ("pivot", "contradiction") for turn in range(1, 21)
    ]  # fmt: skip

    table = replaced_facts(rows)
    assert "| contradiction, turno 9 | 30.000 | 0 % | 0 % | 100 % | 100 % |" in table
    assert "| contradiction, turno 9 | 80.000 | 0 % | 100 % | 0 % | 0 % |" in table


def test_bursts_and_caches_have_their_own_tables():
    assert cells(bursts({10: [line(client_ms=7000)], 1: [line()]}), "10") == ["1", "7.000", "7.000", "7.000", "0"]
    assert cells(caches([line(), line(repeat=2, cache_hit_kind="exact")]), "2")[1:3] == ["100 %", "0 %"]


def test_only_the_tables_of_the_report_are_rewritten():
    report = "Mi lectura.\n<!-- tabla:uno -->\nvieja\n<!-- /tabla -->\nY más."

    filled = fill(report, {"uno": "nueva"})
    assert "vieja" not in filled and filled.startswith("Mi lectura.") and filled.endswith("Y más.")
    assert fill(filled, {"uno": "nueva"}) == filled
    with pytest.raises(KeyError):
        fill(report, {})


def test_what_the_runner_writes_is_what_the_report_reads(tmp_path):
    rows = [line(2), line(1, memory_drift=None)]
    write_csv(tmp_path / "results.csv", rows)

    assert load(tmp_path / "results.csv") == [rows[1], rows[0]]
    assert Run(SCENARIOS["growing"], 0, 1).scenario.name == rows[0]["scenario"]
