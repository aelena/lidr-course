"""The contract of a request: what the API accepts before any prompt is rendered."""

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

    assert request.model_dump(mode="json") == VALID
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
