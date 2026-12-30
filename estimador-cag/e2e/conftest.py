"""El estimador en un navegador real: API, formulario y Chromium, con un modelo que no cuesta nada.

La API se ejecuta en este proceso, en un hilo, para poder cambiar su modelo por un
doble como en los tests unitarios. El formulario se ejecuta como lo hace Streamlit
en producción, en su propio proceso, y de la API solo conoce la dirección.
"""

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from playwright.sync_api import expect

# El conftest de los tests unitarios fija los ajustes (sin key real ni Redis) antes de la app.
import tests.conftest  # noqa: F401

os.environ.update(DAILY_BUDGET_USD="", COST_ALERT_USD="", LOG_LEVEL="WARNING")

from app.main import app  # noqa: E402
from app.services import budget, llm_service  # noqa: E402
from app.services.llm_service import Completion  # noqa: E402
from app.schemas.review import Audit  # noqa: E402
from app.sessions import ProjectUpdate  # noqa: E402
from e2e import doubles  # noqa: E402
from e2e.page import SUBMIT  # noqa: E402

# Un Streamlit en frío, o una grabación ralentizada a propósito, necesita más de los 5 s de serie.
expect.set_options(timeout=15_000)

PROJECT = Path(__file__).parent.parent
RESULTS = PROJECT / "e2e-results"
SHOTS = RESULTS / "capturas"
PIECE = 24  # caracteres por delta del streaming
# Segundos entre deltas. E2E_PAUSE frena la escritura para una grabación que valga la pena ver.
PAUSE = float(os.getenv("E2E_PAUSE", "0.03"))


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _wait_for(url: str, seconds: float = 60) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=2).is_success:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"{url} did not answer in {seconds} s")


@pytest.fixture(scope="session")
def model():
    """El modelo de la API: escribe trozo a trozo y guarda los prompts de las estimaciones."""
    calls = []

    def fake_stream(model, system, messages, *, max_tokens, response_format=None, temperature=None):
        if response_format is ProjectUpdate:
            return Completion(doubles.facts(messages[-1]["content"]), "stop", 310, 20)
        if response_format is Audit:
            return Completion(doubles.audit(messages[-1]["content"]), "stop", 900, 120)
        calls.append({"system": system, "user": messages[-1]["content"]})
        answer = doubles.estimate(system, messages)
        for start in range(0, len(answer), PIECE):
            time.sleep(PAUSE)
            yield answer[start : start + PIECE]
        return Completion(answer, "stop", 1390, 163)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(llm_service.llm_wrapper, "stream", fake_stream)
        yield calls


@pytest.fixture(scope="session")
def api_url(model) -> str:
    """La app de FastAPI, servida por uvicorn en un hilo de este proceso."""
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    _wait_for(f"http://127.0.0.1:{port}/health")
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="session")
def form_url(api_url) -> str:
    """El formulario de Streamlit en su propio proceso, apuntando a la API del test."""
    port = _free_port()
    process = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
            "--server.headless", "true",
            "--server.port", str(port),
            "--server.address", "127.0.0.1",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=PROJECT,
        env={**os.environ, "ESTIMATOR_API_BASE_URL": api_url},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for(f"http://127.0.0.1:{port}/_stcore/health")
        yield f"http://127.0.0.1:{port}"
    finally:
        process.terminate()
        process.wait(timeout=10)


@pytest.fixture(scope="session")
def browser_context_args(browser_context_args) -> dict:
    """Una ventana en español, lo bastante alta para una estimación entera (Streamlit hace el
    scroll dentro de la página, así que una captura completa no es más alta que la ventana);
    pytest-playwright añade el vídeo cuando se le pide."""
    return {**browser_context_args, "viewport": {"width": 1440, "height": 1500}, "locale": "es-ES"}


@pytest.fixture
def form(page, form_url, model):
    """El formulario, cargado y listo, sin nada pedido al modelo ni gastado todavía."""
    model.clear()
    budget.get_spend_store.cache_clear()
    page.goto(form_url)
    page.get_by_role("button", name=SUBMIT).wait_for()
    return page


@pytest.fixture
def shot(page):
    """Guardar una captura en e2e-results/capturas/, cuando Streamlit ha terminado su ejecución."""

    def save(name: str) -> Path:
        SHOTS.mkdir(parents=True, exist_ok=True)
        page.get_by_test_id("stStatusWidget").wait_for(state="hidden")
        page.screenshot(path=SHOTS / f"{name}.png", full_page=True)
        return SHOTS / f"{name}.png"

    return save


@pytest.fixture
def cdp(page):
    """Una línea con el Chromium de la página, en el DevTools Protocol."""
    session = page.context.new_cdp_session(page)
    yield session
    session.detach()
