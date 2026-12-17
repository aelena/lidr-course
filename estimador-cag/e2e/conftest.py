"""The estimator in a real browser: API, form and Chromium, with a model that costs nothing.

The API runs in this process, on a thread, so its model can be replaced by a
double like in the unit tests. The form runs as Streamlit does in production,
in its own process, and only knows the API by its address.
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

# Importing the unit tests' conftest fixes the settings (no real key, no Redis) before the app loads.
import tests.conftest  # noqa: F401

os.environ.update(DAILY_BUDGET_USD="", COST_ALERT_USD="", LOG_LEVEL="WARNING")

from app.main import app  # noqa: E402
from app.services import budget, llm_service  # noqa: E402
from app.services.llm_service import Completion  # noqa: E402
from app.sessions import ProjectUpdate  # noqa: E402
from e2e import doubles  # noqa: E402
from e2e.page import SUBMIT  # noqa: E402

# A cold Streamlit, or a recording slowed down on purpose, needs more than the default 5 s.
expect.set_options(timeout=15_000)

PROJECT = Path(__file__).parent.parent
RESULTS = PROJECT / "e2e-results"
SHOTS = RESULTS / "capturas"
PIECE = 24  # characters per streamed delta
# Seconds between deltas. E2E_PAUSE slows the writing down for a recording worth watching.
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
    """The model behind the API: writes piece by piece and keeps the prompts of the estimations."""
    calls = []

    def fake_stream(model, system, messages, *, max_tokens, response_format=None, temperature=None):
        if response_format is ProjectUpdate:
            return Completion(doubles.facts(messages[-1]["content"]), "stop", 310, 20)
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
    """The FastAPI app served by uvicorn on a thread of this process."""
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
    """The Streamlit form in its own process, pointed at the API of the test."""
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
    """A window in Spanish, tall enough for a whole estimation (Streamlit scrolls inside
    the page, so a full-page capture is no taller than the window); pytest-playwright
    adds the video when asked to."""
    return {**browser_context_args, "viewport": {"width": 1440, "height": 1500}, "locale": "es-ES"}


@pytest.fixture
def form(page, form_url, model):
    """The form, loaded and ready, with nothing asked to the model or spent yet."""
    model.clear()
    budget.get_spend_store.cache_clear()
    page.goto(form_url)
    page.get_by_role("button", name=SUBMIT).wait_for()
    return page


@pytest.fixture
def shot(page):
    """Save a capture under e2e-results/capturas/, once Streamlit has finished its run."""

    def save(name: str) -> Path:
        SHOTS.mkdir(parents=True, exist_ok=True)
        page.get_by_test_id("stStatusWidget").wait_for(state="hidden")
        page.screenshot(path=SHOTS / f"{name}.png", full_page=True)
        return SHOTS / f"{name}.png"

    return save


@pytest.fixture
def cdp(page):
    """A line to the Chromium of the page, in the DevTools Protocol."""
    session = page.context.new_cdp_session(page)
    yield session
    session.detach()
