"""Drives the chat interface with Streamlit's AppTest, end to end through the API.

The interface talks HTTP to the real FastAPI app (in process, through its test
client); only the LLM service behind the API is replaced by a double.
"""

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.context.examples import ESTIMATION_EXAMPLES
from app.main import app as api
from app.routers import estimations
from app.services import budget, llm_service
from app.services.llm_service import Completion, LLMServiceError
from ui import api_client

APP = Path(__file__).parent.parent / "streamlit_app.py"
BASIC = ESTIMATION_EXAMPLES[0]["estimation"]
RESULT = {
    "estimation": BASIC,
    "model": "gpt-4o-mini",
    "provider": "openai",
    "finish_reason": "stop",
    "total_hours": 175,
    "input_tokens": 800,
    "output_tokens": 90,
    "latency_ms": 4200,
    "first_token_ms": 600,
    "cost_usd": 0.000174,
    "cache_hit": False,
    "extracted_requirements": None,
}


class FakeStream:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.result = None

    def __iter__(self):
        yield BASIC[:60]
        if self.error:
            raise self.error
        yield BASIC[60:]
        self.result = RESULT


@pytest.fixture(autouse=True)
def api_in_process(monkeypatch):
    """Point the interface at the FastAPI app instead of a server on the network."""
    monkeypatch.delenv("ESTIMATOR_API_BASE_URL", raising=False)
    monkeypatch.setattr(api_client, "http_client", lambda base_url: TestClient(api))


@pytest.fixture
def conversations(monkeypatch):
    """The conversations that reach the LLM service behind the API, one per call."""
    sent = []

    def fake_stream_estimation(messages, opts=None):
        sent.append(list(messages))
        return FakeStream()

    monkeypatch.setattr(estimations, "stream_estimation", fake_stream_estimation)
    return sent


@pytest.fixture
def app():
    return AppTest.from_file(str(APP), default_timeout=10).run()


def _ask(app: AppTest, text: str) -> AppTest:
    return app.chat_input[0].set_value(text).run()


def _chat(app: AppTest) -> list[tuple[str, str]]:
    return [(message.name, message.markdown[0].value) for message in app.chat_message]


def test_it_starts_with_an_empty_chat(app):
    assert not app.exception
    assert app.title[0].value == "Estimador CAG"
    assert len(app.chat_input) == 1
    assert len(app.chat_message) == 0


def test_a_transcription_gets_an_estimation(app, conversations):
    _ask(app, "El cliente quiere un inventario")

    assert not app.exception
    assert _chat(app) == [("user", "El cliente quiere un inventario"), ("assistant", BASIC)]
    assert conversations == [[{"role": "user", "content": "El cliente quiere un inventario"}]]


def test_the_conversation_stays_on_screen_and_travels_with_each_question(app, conversations):
    _ask(app, "El cliente quiere un inventario")
    _ask(app, "¿Y sin el dashboard?")

    assert [name for name, _ in _chat(app)] == ["user", "assistant", "user", "assistant"]
    assert conversations[1] == [
        {"role": "user", "content": "El cliente quiere un inventario"},
        {"role": "assistant", "content": BASIC},
        {"role": "user", "content": "¿Y sin el dashboard?"},
    ]
    assert app.session_state["messages"][-1] == {"role": "assistant", "content": BASIC}


def test_a_provider_failure_is_shown_and_not_stored(app, monkeypatch):
    monkeypatch.setattr(
        estimations,
        "stream_estimation",
        lambda messages, opts=None: FakeStream(LLMServiceError("OpenAI request failed")),
    )

    _ask(app, "El cliente quiere un inventario")

    assert not app.exception
    assert "OpenAI request failed" in app.error[0].value
    assert app.session_state["messages"] == []


# --- the API is the only way to the model ------------------------------------


def test_the_interface_imports_nothing_from_the_service():
    source = APP.read_text(encoding="utf-8") + Path(api_client.__file__).read_text(encoding="utf-8")

    assert "from app" not in source and "import app" not in source
    assert "openai" not in source.lower().replace("openai request", "")


def test_when_the_api_is_down_the_page_says_how_to_start_it(monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(
        api_client,
        "http_client",
        lambda base_url: httpx.Client(base_url=base_url, transport=httpx.MockTransport(refuse)),
    )

    app = AppTest.from_file(str(APP), default_timeout=10).run()

    assert not app.exception
    assert "No se pudo conectar con la API en http://127.0.0.1:8000" in app.error[0].value
    assert "uvicorn" in app.error[0].value
    assert len(app.chat_input) == 0
    assert app.button[0].label == "Reintentar"


def test_the_api_address_comes_from_the_environment(monkeypatch):
    asked = []
    monkeypatch.setenv("ESTIMATOR_API_BASE_URL", "http://estimador.test:9000")
    monkeypatch.setattr(
        api_client, "http_client", lambda base_url: asked.append(base_url) or TestClient(api)
    )

    AppTest.from_file(str(APP), default_timeout=10).run()

    assert asked == ["http://estimador.test:9000"]


def test_the_api_address_can_come_from_streamlit_secrets(monkeypatch, tmp_path):
    asked = []
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.setattr(
        api_client, "http_client", lambda base_url: asked.append(base_url) or TestClient(api)
    )
    app = AppTest.from_file(str(APP), default_timeout=10)
    app.secrets["ESTIMATOR_API_BASE_URL"] = "http://from-secrets.test"

    app.run()

    assert asked == ["http://from-secrets.test"]


def test_an_invalid_request_shows_the_problem_the_api_reports():
    stream = api_client.EstimationStream(TestClient(api), "   ", history=[])

    with pytest.raises(api_client.ApiError, match="The request is not valid: /transcription"):
        list(stream)


# --- sidebar ---------------------------------------------------------------


def _metrics(app: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in app.sidebar.metric}


def test_the_sidebar_shows_the_system_prompt_the_service_sends(app):
    prompt, context = app.sidebar.expander

    assert prompt.code[0].value == llm_service.build_system_prompt()
    assert "System prompt" in prompt.label
    assert "3 estimaciones" in context.label
    assert [code.value for code in context.code] == [
        example["estimation"] for example in ESTIMATION_EXAMPLES[:3]
    ]


def test_the_sidebar_has_nothing_to_edit(app):
    sidebar = app.sidebar

    assert not (sidebar.text_input or sidebar.text_area or sidebar.selectbox)
    assert not (sidebar.number_input or sidebar.slider or sidebar.checkbox)


def test_before_the_first_call_the_sidebar_names_the_configured_model(app):
    assert _metrics(app) == {}
    assert any("gpt-4o-mini" in text.value for text in app.sidebar.markdown)


def test_the_sidebar_shows_the_metrics_of_the_last_call(app, conversations):
    _ask(app, "El cliente quiere un inventario")

    assert _metrics(app) == {
        "Tokens de entrada": "800",
        "Tokens de salida": "90",
        "Tiempo de respuesta": "4,2 s",
        "Primer token": "0,6 s",
        "Coste": "0,00017 USD",
    }
    assert any("gpt-4o-mini" in text.value for text in app.sidebar.markdown)
    assert app.session_state["last_call"]["input_tokens"] == 800
    assert "estimation" not in app.session_state["last_call"]


def test_a_new_conversation_clears_the_chat_and_the_metrics(app, conversations):
    _ask(app, "El cliente quiere un inventario")

    app.sidebar.button[0].click().run()

    assert len(app.chat_message) == 0
    assert _metrics(app) == {}
    assert app.session_state["messages"] == []


def test_a_call_to_a_model_without_a_price_shows_no_cost(app, monkeypatch):
    stream = FakeStream()
    monkeypatch.setattr(estimations, "stream_estimation", lambda messages, opts=None: stream)
    monkeypatch.setitem(RESULT, "cost_usd", None)

    _ask(app, "El cliente quiere un inventario")

    assert _metrics(app)["Coste"] == "sin precio"


def test_an_answer_from_the_cache_is_marked_in_the_sidebar(app, monkeypatch):
    stream = FakeStream()
    monkeypatch.setattr(estimations, "stream_estimation", lambda messages, opts=None: stream)
    monkeypatch.setitem(RESULT, "cache_hit", True)

    _ask(app, "El cliente quiere un inventario")

    assert any("cache" in note.value for note in app.sidebar.info)


def test_an_answer_from_the_model_has_no_cache_mark(app, conversations):
    _ask(app, "El cliente quiere un inventario")

    assert len(app.sidebar.info) == 0


# --- sidebar: the day's spend --------------------------------------------------


@pytest.fixture
def provider(monkeypatch):
    """Run the real service behind the API, with the provider answering 800 + 90 tokens."""

    def fake_stream(model, system, messages, *, max_tokens, reasoning_effort=None):
        yield BASIC
        return Completion(BASIC, "stop", 800, 90)

    monkeypatch.setattr(llm_service.llm_wrapper, "stream", fake_stream)


def _open() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=10).run()


def _sidebar_text(app: AppTest) -> str:
    sidebar = app.sidebar
    elements = [*sidebar.markdown, *sidebar.caption, *sidebar.warning]
    return "\n".join(element.value for element in elements)


def test_the_sidebar_shows_the_spend_of_the_day(app):
    assert "Gasto de hoy" in [header.value for header in app.sidebar.subheader]
    assert "**0,0000 USD**" in _sidebar_text(app)
    assert "Sin presupuesto diario configurado" in _sidebar_text(app)


def test_the_sidebar_shows_the_spend_against_the_daily_budget(spending, monkeypatch):
    monkeypatch.setattr(spending, "daily_budget_usd", 2.0)
    budget.record_spend(0.25)

    app = _open()

    assert not app.exception
    assert "**0,2500 USD** de 2,00 USD" in _sidebar_text(app)
    assert not app.sidebar.warning


def test_the_spend_is_updated_when_a_stream_ends(app, provider):
    _ask(app, "El cliente quiere un inventario")

    assert not app.exception
    assert _metrics(app)["Coste"] == "0,00017 USD"
    assert "**0,0002 USD**" in _sidebar_text(app)
    assert budget.spent_today() == 0.000174


def test_a_spent_budget_is_shown_in_the_chat_and_in_the_sidebar(spending, monkeypatch, provider):
    monkeypatch.setattr(spending, "daily_budget_usd", 1.0)
    budget.record_spend(1.25)
    app = _open()

    _ask(app, "El cliente quiere un inventario")

    assert not app.exception
    assert "The daily budget has been reached" in app.error[0].value
    assert "Spent 1.2500 USD" in app.error[0].value
    assert app.session_state["messages"] == []
    assert "**1,2500 USD** de 1,00 USD" in _sidebar_text(app)
    assert "la API rechaza las llamadas" in app.sidebar.warning[0].value


def test_with_the_warn_action_the_sidebar_says_the_api_keeps_answering(
    spending, monkeypatch, provider
):
    monkeypatch.setattr(spending, "daily_budget_usd", 1.0)
    monkeypatch.setattr(spending, "budget_action", "warn")
    budget.record_spend(1.25)
    app = _open()

    _ask(app, "El cliente quiere un inventario")

    assert _chat(app)[-1] == ("assistant", BASIC)
    assert "sigue respondiendo" in app.sidebar.warning[0].value


def test_the_client_reads_the_usage_the_api_reports(spending, monkeypatch):
    monkeypatch.setattr(spending, "daily_budget_usd", 2.0)
    budget.record_spend(0.5)

    usage = api_client.fetch_usage(TestClient(api))

    assert usage == {
        "day": budget.today().isoformat(),
        "spent_usd": 0.5,
        "budget_usd": 2.0,
        "budget_action": "block",
        "remaining_usd": 1.5,
    }
