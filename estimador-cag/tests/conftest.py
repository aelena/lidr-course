import os

RUN_LLM_EVAL = os.getenv("RUN_LLM_EVAL") == "1"

# Settings are validated when app.main is imported, so set them first. Real
# environment variables take priority over .env, which keeps tests independent
# of the developer's local configuration. With RUN_LLM_EVAL=1 the real .env is
# used instead, because the evaluation tests call the provider.
if not RUN_LLM_EVAL:
    os.environ["OPENAI_API_KEY"] = "test-key"
    os.environ["LLM_PROVIDER"] = "openai"
    os.environ["LLM_MODEL"] = "gpt-4o-mini"
    os.environ["LLM_FALLBACK_MODEL"] = ""

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from app.services import budget


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(autouse=True)
def spending(monkeypatch):
    """Start every test with nothing spent and no thresholds, whatever .env says.

    Yields the settings, so a test can set a threshold with `monkeypatch.setattr`.
    """
    settings = get_settings()
    monkeypatch.setattr(settings, "daily_budget_usd", None)
    monkeypatch.setattr(settings, "budget_action", "block")
    monkeypatch.setattr(settings, "cost_alert_usd", None)
    monkeypatch.setattr(settings, "llm_fallback_model", None)
    budget.get_spend_store.cache_clear()
    yield settings
    budget.get_spend_store.cache_clear()
