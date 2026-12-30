import os

RUN_LLM_EVAL = os.getenv("RUN_LLM_EVAL") == "1"

# Los ajustes se validan al importar app.main, así que se fijan antes. Las variables
# de entorno reales tienen prioridad sobre .env, y así los tests no dependen de la
# configuración local de quien desarrolla. Con RUN_LLM_EVAL=1 se usa el .env real,
# porque los tests de evaluación llaman al proveedor.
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
from redis import Redis

from app.config import get_settings
from app.main import app
from app.schemas.estimation import EstimationRequest
from app.schemas.result import Estimation
from app.schemas.review import Audit
from app.services import budget, cache, llm_service, semantic_cache
from app.services.llm_wrapper import Completion
from app.services.summary import Summary
from app.sessions import ProjectUpdate

# Una petición como la envía un cliente.
BODY = {
    "description": "Una app para que los socios de un club de pádel reserven pista y paguen.",
    "project_type": "mobile_app",
    "detail_level": "medium",
    "output_format": "phases_table",
}
# Lo que escribe el modelo: horas y perfiles, nunca un coste ni un total. Es tan profundo como
# pide el nivel detallado, así que responde a cualquier petición; los demás omiten una parte.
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
# Lo que escribe el extractor tras un turno que solo aporta el tamaño del equipo.
FACTS = {
    "project_name": None,
    "assumed_team_size": 3,
    "technologies_added": [],
    "technologies_dropped": [],
    "agreed_scope": None,
}
# Los datos que recibe un cliente para BODY, que pide el nivel de detalle medio.
ESTIMATION = Estimation(**DRAFT).at("medium").model_dump(mode="json")
# Lo que lee el cliente para BODY: la misma estimación, con precios y maquetada por el servicio.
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
    """Una estimación como la del modelo; un test nombra solo los campos que le importan."""
    return lambda **fields: Estimation(**{**DRAFT, **fields})


@pytest.fixture
def model(monkeypatch):
    """El modelo que hay detrás del servicio: emite `answers` por orden y repite la última.

    Una respuesta es un texto, una función del prompt al texto o una excepción que
    corta el streaming a medias. `calls` guarda lo que recibió cada llamada. Las
    preguntas sobre los hechos de un proyecto se responden con `facts` y se guardan en
    `fact_calls`; los resúmenes, con `summaries` y en `summary_calls`; y los cotejos
    del crítico, con `audits` y en `critic_calls`.
    """
    state = SimpleNamespace(
        calls=[], answers=[DRAFT_JSON], fact_calls=[], facts=[json.dumps(FACTS)],
        summary_calls=[], summaries=['{"summary": "Resumen de lo anterior."}'],
        critic_calls=[], audits=['{"ruled_out": [], "requirements": [], "phases": []}'],
        tokens=(800, 90), finish_reason="stop", pieces=3,
    )

    def fake_stream(model, system, messages, *, max_tokens, response_format=None, temperature=None):
        calls, answers = {
            ProjectUpdate: (state.fact_calls, state.facts),
            Summary: (state.summary_calls, state.summaries),
            Audit: (state.critic_calls, state.audits),
        }.get(response_format, (state.calls, state.answers))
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
    """Construir una petición válida; un test nombra solo los campos que le importan."""
    return lambda **fields: EstimationRequest(**{**BODY, **fields})


# Con un Redis de verdad aquí, cada test que usa Redis se ejecuta dos veces: simulado y real.
REAL_REDIS = os.environ.get("TEST_REDIS_URL", "")


@pytest.fixture(scope="session")
def real_redis():
    """El Redis de `TEST_REDIS_URL`. Los tests lo vacían, así que no puede ser la base 0,
    que es la que usa la aplicación."""
    client = Redis.from_url(REAL_REDIS, decode_responses=True, socket_timeout=2)
    if not client.connection_pool.connection_kwargs.get("db"):
        pytest.exit("TEST_REDIS_URL must name a database other than 0, such as /15", 2)
    client.ping()
    yield client
    client.close()


@pytest.fixture(params=["fake", "real"] if REAL_REDIS else ["fake"])
def redis(request, monkeypatch):
    """Un Redis vacío para el test, en lugar del que abriría REDIS_URL."""
    if real := request.param == "real":
        client = request.getfixturevalue("real_redis")
        client.flushdb()
    else:
        client = fakeredis.FakeRedis(decode_responses=True)
    for module in (cache, budget, semantic_cache):
        monkeypatch.setattr(module, "get_redis", lambda: client)
    yield client
    if real:
        client.flushdb()


@pytest.fixture(autouse=True)
def spending(monkeypatch):
    """Empezar cada test sin nada gastado y sin umbrales, diga lo que diga .env.

    Entrega los ajustes, para que un test pueda poner un umbral con `monkeypatch.setattr`.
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


# --- el badge de tests del README ----------------------------------------------------

BADGE = Path(__file__).parent.parent / "badges" / "tests.json"


def badge(passed: int, skipped: int) -> dict:
    """Lo que dibuja shields.io: https://shields.io/badges/endpoint-badge."""
    message = f"{passed} passed" + (f" · {skipped} skipped" if skipped else "")
    return {"schemaVersion": 1, "label": "unit tests", "message": message, "color": "brightgreen"}


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    """Actualizar el badge tras una ejecución en verde de la suite completa, y solo entonces:
    ejecutar unos pocos tests, o tener alguno en rojo, no dice nada de la suite."""
    whole_suite = (
        config.args == config.getini("testpaths")
        and not config.option.keyword
        and not config.option.markexpr
        and not config.option.ignore
        and not REAL_REDIS
    )
    if exitstatus != 0 or not whole_suite or RUN_LLM_EVAL:
        return
    passed, skipped = (len(terminalreporter.stats.get(key, [])) for key in ("passed", "skipped"))
    text = json.dumps(badge(passed, skipped), ensure_ascii=False, indent=2) + "\n"
    if not BADGE.is_file() or BADGE.read_text(encoding="utf-8") != text:
        BADGE.parent.mkdir(exist_ok=True)
        BADGE.write_text(text, encoding="utf-8", newline="\n")
