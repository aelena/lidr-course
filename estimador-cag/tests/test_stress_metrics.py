"""Las métricas de la prueba de carga, sus escenarios y sus adjuntos."""

import pytest

from evals.stress.fixtures.build_pdfs import PLANTED, SIZES_KB, pdf_of, text_of
from evals.stress.metrics import CostBudgetMetric, LatencyBudgetMetric, MemoryDriftMetric
from evals.stress.scenarios import CONTRADICTION, GROWING, PIVOT, SCENARIOS


def snapshot(*, name=None, technologies=(), scope=None, anchors=(), summary=None) -> dict:
    """Una conversación como la da la API, solo con lo que miran las métricas."""
    return {
        "project_metadata": {
            "project_name": name, "assumed_team_size": None,
            "mentioned_technologies": list(technologies), "agreed_scope": scope,
        },
        "agreements": list(anchors),
        "summary": summary,
    }  # fmt: skip


# --- los presupuestos --------------------------------------------------------------------


@pytest.mark.parametrize(("spent", "score"), [(3999, 1.0), (4000, 1.0), (4001, 0.0)])
def test_the_latency_budget_includes_its_limit(spent, score):
    result = LatencyBudgetMetric(4000).evaluate({"latency_ms": spent})

    assert (result.name, result.score, result.passed) == ("latency_budget", score, bool(score))
    assert result.details == f"{spent} ms of 4000 ms"


@pytest.mark.parametrize(("spent", "passed"), [(0.0, True), (0.002, True), (0.0021, False)])
def test_the_cost_budget_includes_its_limit(spent, passed):
    assert CostBudgetMetric(0.002).evaluate({"cost_usd": spent}).passed is passed


def test_an_unknown_cost_does_not_pass_for_a_cheap_one():
    result = CostBudgetMetric(1).evaluate({"cost_usd": None})

    assert not result.passed and "unknown" in result.details


# --- la deriva de la memoria -------------------------------------------------------------


@pytest.mark.parametrize(
    ("memory", "place"),
    [
        ({"name": "Nimbus"}, "metadata"),
        ({"technologies": ["React", "nimbus"]}, "metadata"),
        ({"scope": "El SaaS NIMBUS para compras."}, "metadata"),
        ({"anchors": ["Nimbus: contrato firmado."]}, "anchors"),
        ({"summary": "Se habló de Nimbus."}, "summary"),
    ],
)
def test_a_fact_is_kept_wherever_it_survives(memory, place):
    result = MemoryDriftMetric("Nimbus").evaluate(snapshot(**memory))

    assert result.passed and result.score == 1.0 and result.details == f"'Nimbus' in {place}"


def test_a_fact_that_is_nowhere_is_lost():
    result = MemoryDriftMetric("Nimbus").evaluate(snapshot(name="Helios", summary="Otra cosa."))

    assert (result.score, result.passed, result.details) == (0.0, False, "'Nimbus' nowhere")


def test_an_empty_memory_has_lost_everything():
    assert not MemoryDriftMetric("Nimbus").evaluate(snapshot()).passed


def test_a_fact_is_a_whole_word():
    assert not MemoryDriftMetric("SAP").evaluate(snapshot(scope="Avisos por WhatsApp.")).passed


def test_a_fact_may_be_written_in_other_ways():
    metric = MemoryDriftMetric("80.000", also=("80k",))

    assert metric.evaluate(snapshot(summary="Presupuesto de 80k€.")).passed
    assert not metric.evaluate(snapshot(summary="Presupuesto de 180.000 euros.")).passed


def test_only_the_chosen_places_count():
    memory = snapshot(technologies=["Flutter"], scope="Antes era React.")

    assert not MemoryDriftMetric("React", ["technologies"]).evaluate(memory).passed
    assert MemoryDriftMetric("React", ["technologies", "scope"]).found_in(memory) == ["scope"]


# --- los escenarios ----------------------------------------------------------------------


@pytest.mark.parametrize("scenario", SCENARIOS.values(), ids=lambda s: s.name)
def test_each_scenario_has_twenty_turns_and_a_fact_in_each(scenario):
    assert len(scenario.steps) == 20 and all(step.facts for step in scenario.steps)
    for step in scenario.steps:
        assert MemoryDriftMetric(step.facts[0].text, also=step.facts[0].also).evaluate(
            snapshot(summary=step.message)
        ).passed  # fmt: skip


def test_a_turn_expects_the_facts_of_those_before_it():
    assert GROWING.expected(1) == []
    assert [(k.fact.text, k.since) for k in GROWING.expected(3)] == [("Nimbus", 1), ("Okta", 2)]


@pytest.mark.parametrize(
    ("scenario", "turn", "old", "new"), [(PIVOT, 5, "React", "Flutter"), (CONTRADICTION, 8, "30.000", "80.000")]
)
def test_a_replaced_fact_is_expected_until_the_turn_that_replaces_it(scenario, turn, old, new):
    def expected(turn):
        return {known.fact.text for known in scenario.expected(turn)}

    assert old in expected(turn - 1) and old not in expected(turn)
    assert new not in expected(turn) and new in expected(turn + 1)


# --- los adjuntos ------------------------------------------------------------------------


@pytest.mark.parametrize("size", SIZES_KB)
def test_an_attachment_has_its_size_and_every_planted_requirement(size):
    text = text_of(size)

    assert size * 1000 <= len(text) < size * 1000 + 500
    for depth, mark in PLANTED.items():
        assert text.count(mark) == 1 and abs(text.index(mark) / len(text) - depth) < 0.1


def test_the_same_attachment_is_always_the_same_file():
    first = pdf_of(5)
    pdf_of.cache_clear()

    assert pdf_of(5) == first
