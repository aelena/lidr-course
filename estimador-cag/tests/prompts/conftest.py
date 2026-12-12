import pytest
from structlog.testing import capture_logs


@pytest.fixture
def rendered():
    """The events the loader logs during the test."""
    with capture_logs() as events:
        yield events
