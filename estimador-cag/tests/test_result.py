"""La estimación como datos: qué puede escribir un modelo y qué se calcula a partir de ello."""

import json

import pytest
from openai.lib._pydantic import to_strict_json_schema
from pydantic import ValidationError

from app.schemas.result import PROFILES, RATES, Estimation, Profile
from tests.conftest import DRAFT, DRAFT_JSON

PHASE = DRAFT["phases"][0]


def test_costs_and_totals_are_worked_out_from_hours_and_profiles(draft):
    estimation = draft()

    assert [phase.cost_eur for phase in estimation.phases] == [1800, 6050, 3850, 1200]
    assert (estimation.total_hours, estimation.total_cost_eur) == (250, 12900)


def test_a_total_the_model_writes_anyway_is_ignored(draft):
    """El error que elimina este esquema: gpt-4o-mini puso 11.850 a fases que sumaban 10.850."""
    assert draft(total_cost_eur=1, total_hours=1).total_cost_eur == 12900


def test_the_model_is_not_asked_for_what_is_computed():
    schema = json.dumps(to_strict_json_schema(Estimation))

    assert "cost_eur" not in schema and "total_" not in schema


def test_the_schema_uses_no_keyword_a_strict_provider_may_reject():
    schema = json.dumps(Estimation.model_json_schema())

    assert not [k for k in ("minLength", "minimum", "exclusiveMinimum", "minItems") if k in schema]


def test_every_profile_has_a_rate_and_a_description():
    assert set(RATES) == set(PROFILES) == set(Profile)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"title": "  "}, "must not be blank"),
        ({"phases": [{**PHASE, "hours": 0}]}, "must be at least 1"),
        ({"phases": [{**PHASE, "profile": "wizard"}]}, "'development', 'design'"),
        ({"weeks_min": 12}, "weeks_min must be at least 1 and not greater"),
        ({"weeks_min": 0}, "weeks_min must be at least 1"),
        ({"team": " "}, "team must not be blank"),
        ({"confidence_pct": 101}, "between 0 and 100"),
    ],
)
def test_an_estimation_that_makes_no_sense_is_rejected(draft, fields, message):
    with pytest.raises(ValidationError, match=message):
        draft(**fields)


def test_without_phases_neither_a_team_nor_a_duration_is_needed(draft):
    nothing = draft(phases=[], team="", weeks_min=0, weeks_max=0, confidence_pct=5)

    assert (nothing.total_hours, nothing.total_cost_eur) == (0, 0)


def test_what_is_written_reads_back_the_same(draft):
    assert json.loads(draft().as_written()) == json.loads(DRAFT_JSON)


def test_only_the_detailed_level_keeps_assumptions_and_risks(draft):
    risks = [{"risk": "Retrasos.", "mitigation": "Margen."}]
    full = draft(phases=[{**PHASE, "assumptions": ["Hay marca."]}], risks=risks)

    assert full.at("detailed") == full
    for level in ("summary", "medium"):
        assert full.at(level).risks == [] and full.at(level).phases[0].assumptions == []
    assert full.risks  # `at` devuelve otra estimación
