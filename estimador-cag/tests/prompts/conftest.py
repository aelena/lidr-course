import pytest
from structlog.testing import capture_logs

from app.schemas.estimation import EstimationRequest

DESCRIPTION = "Una app para que los socios de un club de pádel reserven pista y paguen."


@pytest.fixture
def make_request():
    """Build a valid request; a test names only the fields it cares about."""

    def make(**fields) -> EstimationRequest:
        return EstimationRequest(
            **{
                "description": DESCRIPTION,
                "project_type": "web_saas",
                "detail_level": "medium",
                "output_format": "phases_table",
                **fields,
            }
        )

    return make


@pytest.fixture
def rendered():
    """The `prompt_rendered` events the loader logs during the test."""
    with capture_logs() as events:
        yield events
