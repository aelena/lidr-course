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
    os.environ["REDIS_URL"] = ""

import json
from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from app.schemas.estimation import EstimationRequest
from app.services import budget, cache

# A request as a client sends it, and an estimation as a model could answer it.
BODY = {
    "description": "Una app para que los socios de un club de pádel reserven pista y paguen.",
    "project_type": "mobile_app",
    "detail_level": "medium",
    "output_format": "phases_table",
}
ANSWER = """\
## Estimación: App de Reservas del Club de Pádel

| Fase | Horas | Coste (EUR) |
|---|---:|---:|
| Diseño UI/UX | 40 | 1.800 |
| App móvil (iOS y Android) | 110 | 6.050 |
| Backend de reservas y pagos | 70 | 3.850 |
| Testing y QA | 30 | 1.200 |
| **Total** | **250** | **12.900** |

- **Equipo recomendado:** 2 desarrolladores móviles + 1 desarrollador backend
- **Duración estimada:** 8-10 semanas"""


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def make_request():
    """Build a valid request; a test names only the fields it cares about."""
    return lambda **fields: EstimationRequest(**{**BODY, **fields})


@pytest.fixture
def redis(monkeypatch):
    """A Redis that lives in the test, in place of the one REDIS_URL would open."""
    fake = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(cache, "get_redis", lambda: fake)
    monkeypatch.setattr(budget, "get_redis", lambda: fake)
    return fake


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
    monkeypatch.setattr(settings, "redis_url", None)
    budget.get_spend_store.cache_clear()
    yield settings
    budget.get_spend_store.cache_clear()


# --- the tests badge of the README ---------------------------------------------------

BADGE = Path(__file__).parent.parent / "badges" / "tests.json"


def badge(passed: int, skipped: int) -> dict:
    """What shields.io draws: https://shields.io/badges/endpoint-badge."""
    message = f"{passed} passed" + (f" · {skipped} skipped" if skipped else "")
    return {"schemaVersion": 1, "label": "unit tests", "message": message, "color": "brightgreen"}


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    """Refresh the badge after a green run of the whole suite, and only then:
    a run of a few tests, or one with failures, says nothing about the suite."""
    whole_suite = (
        config.args == config.getini("testpaths")
        and not config.option.keyword
        and not config.option.markexpr
    )
    if exitstatus != 0 or not whole_suite or RUN_LLM_EVAL:
        return
    passed, skipped = (len(terminalreporter.stats.get(key, [])) for key in ("passed", "skipped"))
    text = json.dumps(badge(passed, skipped), ensure_ascii=False, indent=2) + "\n"
    if not BADGE.is_file() or BADGE.read_text(encoding="utf-8") != text:
        BADGE.parent.mkdir(exist_ok=True)
        BADGE.write_text(text, encoding="utf-8", newline="\n")
