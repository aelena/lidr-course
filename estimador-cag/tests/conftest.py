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
    os.environ["MODERATION_MODEL"] = ""

import json
from pathlib import Path
from types import SimpleNamespace

import fakeredis
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from app.schemas.estimation import EstimationRequest
from app.schemas.result import Estimation
from app.services import budget, cache, llm_service, semantic_cache
from app.services.llm_wrapper import Completion
from app.sessions import ProjectUpdate

# A request as a client sends it.
BODY = {
    "description": "Una app para que los socios de un club de pádel reserven pista y paguen.",
    "project_type": "mobile_app",
    "detail_level": "medium",
    "output_format": "phases_table",
}
# What the model writes: hours and profiles, never a cost or a total. It is as deep as
# the detailed level asks, so it answers any request; the others leave part of it out.
DRAFT = {
    "language": "es",
    "title": "App de Reservas del Club de Pádel",
    "phases": [
        {"name": name, "covers": covers, "profile": profile, "hours": hours, "assumptions": ["Una sede."]}
        for name, covers, profile, hours in (
            ("Diseño UI/UX", "Pantallas de reserva y pago.", "design", 40),
            ("App móvil (iOS y Android)", "La app de los socios.", "development", 110),
            ("Backend de reservas y pagos", "Pistas, horarios y cobros.", "development", 70),
            ("Testing y QA", "Pruebas de reserva y de cobro.", "qa", 30),
        )
    ],
    "team": "2 desarrolladores móviles + 1 desarrollador backend",
    "weeks_min": 8,
    "weeks_max": 10,
    "risks": [
        {"risk": "Las tiendas rechazan la app.", "mitigation": "Enviarla dos semanas antes."},
        {"risk": "La pasarela tarda en activarse.", "mitigation": "Pedirla al empezar."},
        {"risk": "Dos socios reservan la misma pista.", "mitigation": "Bloquearla al pagar."},
    ],
    "caveat": "No incluye la gestión de torneos.",
    "confidence_pct": 75,
}
DRAFT_JSON = json.dumps(DRAFT, ensure_ascii=False)
# What the extractor writes after a turn that brings nothing but the size of the team.
FACTS = {
    "project_name": None,
    "assumed_team_size": 3,
    "technologies_added": [],
    "technologies_dropped": [],
    "agreed_scope": None,
}
# The data a client gets for BODY, which asks for the medium level of detail.
ESTIMATION = Estimation(**DRAFT).at("medium").model_dump(mode="json")
# What the client reads for BODY: the same estimation, priced and laid out by the service.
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
- **Duración estimada:** 8-10 semanas
- **Confianza:** 75 %
- **A tener en cuenta:** No incluye la gestión de torneos.

### Qué cubre cada fase

- **Diseño UI/UX:** Pantallas de reserva y pago.
- **App móvil (iOS y Android):** La app de los socios.
- **Backend de reservas y pagos:** Pistas, horarios y cobros.
- **Testing y QA:** Pruebas de reserva y de cobro."""


@pytest.fixture
def draft():
    """Build an estimation as the model would; a test names only the fields it cares about."""
    return lambda **fields: Estimation(**{**DRAFT, **fields})


@pytest.fixture
def model(monkeypatch):
    """The model behind the service: streams `answers` in turn and repeats the last one.

    An answer is a text, a function from the prompt to the text, or an exception
    that breaks the stream halfway. `calls` keeps what each call received. The
    questions about the facts of a project are answered from `facts`, and kept in
    `fact_calls`.
    """
    state = SimpleNamespace(
        calls=[], answers=[DRAFT_JSON], fact_calls=[], facts=[json.dumps(FACTS)], tokens=(800, 90), finish_reason="stop", pieces=3
    )

    def fake_stream(model, system, messages, *, max_tokens, response_format=None, temperature=None):
        about_facts = response_format is ProjectUpdate
        calls, answers = (
            (state.fact_calls, state.facts) if about_facts else (state.calls, state.answers)
        )
        answer = answers[min(len(calls), len(answers) - 1)]
        calls.append({"model": model, "system": system, "messages": messages})
        if callable(answer) and not isinstance(answer, Exception):
            answer = answer(str(messages[-1]["content"]))
        text = DRAFT_JSON[:200] if isinstance(answer, Exception) else answer
        size = len(text) // state.pieces + 1
        yield from (text[start : start + size] for start in range(0, len(text), size))
        if isinstance(answer, Exception):
            raise answer
        return Completion(text, state.finish_reason, *state.tokens)

    monkeypatch.setattr(llm_service.llm_wrapper, "stream", fake_stream)
    return state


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
    monkeypatch.setattr(semantic_cache, "get_redis", lambda: fake)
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
    monkeypatch.setattr(settings, "moderation_model", None)
    monkeypatch.setattr(settings, "semantic_cache", "off")
    monkeypatch.setattr(settings, "attachment_mode", "extract")
    monkeypatch.setattr(settings, "memory_model", None)
    monkeypatch.setattr(settings, "max_turns", 6)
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
        and not config.option.ignore
    )
    if exitstatus != 0 or not whole_suite or RUN_LLM_EVAL:
        return
    passed, skipped = (len(terminalreporter.stats.get(key, [])) for key in ("passed", "skipped"))
    text = json.dumps(badge(passed, skipped), ensure_ascii=False, indent=2) + "\n"
    if not BADGE.is_file() or BADGE.read_text(encoding="utf-8") != text:
        BADGE.parent.mkdir(exist_ok=True)
        BADGE.write_text(text, encoding="utf-8", newline="\n")
