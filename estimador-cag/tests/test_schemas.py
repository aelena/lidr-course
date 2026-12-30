"""El contrato de una petición: lo que acepta la API antes de escribir ningún prompt."""

import pytest
from pydantic import ValidationError

from app.schemas.estimation import DetailLevel, EstimationRequest, OutputFormat, ProjectType

VALID = {
    "description": "Una intranet para gestionar las vacaciones de la plantilla.",
    "project_type": "internal_tool",
    "detail_level": "summary",
    "output_format": "narrative",
}


def test_a_request_is_a_description_and_three_choices():
    request = EstimationRequest(**VALID)

    assert request.model_dump(mode="json") == {**VALID, "reference_projects": None}
    assert (request.project_type, request.detail_level, request.output_format) == (
        ProjectType.INTERNAL_TOOL,
        DetailLevel.SUMMARY,
        OutputFormat.NARRATIVE,
    )


@pytest.mark.parametrize("field", VALID)
def test_every_field_is_required(field):
    with pytest.raises(ValidationError):
        EstimationRequest(**{key: value for key, value in VALID.items() if key != field})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("project_type", "MOBILE_APP"),
        ("project_type", "blockchain"),
        ("detail_level", "exhaustive"),
        ("output_format", "json"),
    ],
)
def test_a_choice_outside_its_enum_is_rejected(field, value):
    with pytest.raises(ValidationError):
        EstimationRequest(**{**VALID, field: value})


@pytest.mark.parametrize("length", [20, 2000])
def test_a_description_within_the_limits_is_accepted(length):
    assert len(EstimationRequest(**{**VALID, "description": "x" * length}).description) == length


@pytest.mark.parametrize("description", ["x" * 19, "x" * 2001, " " * 40, f"   {'x' * 19}   "])
def test_a_description_too_short_too_long_or_blank_is_rejected(description):
    with pytest.raises(ValidationError):
        EstimationRequest(**{**VALID, "description": description})


def test_the_whitespace_around_a_description_is_dropped():
    padded = f"\n  {VALID['description']}  \n"

    assert EstimationRequest(**{**VALID, "description": padded}).description == VALID["description"]


# --- proyectos de referencia ---------------------------------------------------------

REFERENCE = {"name": "Portal de socios", "hours": 180, "cost_eur": 9900}


def test_reference_projects_are_optional_and_typed():
    request = EstimationRequest(**VALID, reference_projects=[REFERENCE, {**REFERENCE, "notes": " Sin pagos. "}])

    first, second = request.reference_projects
    assert (first.name, first.hours, first.cost_eur, first.notes) == ("Portal de socios", 180, 9900, None)
    assert second.notes == "Sin pagos."


@pytest.mark.parametrize(
    "invalid",
    [
        {"name": "ab"},
        {"hours": 0},
        {"cost_eur": -1},
        {"hours": "muchas"},
        {"notes": "x" * 301},
    ],
    ids=lambda invalid: next(iter(invalid)),
)
def test_a_reference_project_outside_its_limits_is_rejected(invalid):
    with pytest.raises(ValidationError):
        EstimationRequest(**VALID, reference_projects=[{**REFERENCE, **invalid}])


def test_no_more_than_five_reference_projects():
    assert EstimationRequest(**VALID, reference_projects=[REFERENCE] * 5)
    with pytest.raises(ValidationError):
        EstimationRequest(**VALID, reference_projects=[REFERENCE] * 6)
