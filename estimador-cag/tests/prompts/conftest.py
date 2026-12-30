import pytest
from structlog.testing import capture_logs


@pytest.fixture
def rendered():
    """Los eventos que el loader anota en el log durante el test."""
    with capture_logs() as events:
        yield events
