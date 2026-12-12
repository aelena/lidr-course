"""Cost and daily budget as a client of the API sees them; the provider is a double."""

import json

import pytest

from app import problems
from app.config import Settings
from app.services import budget, llm_service
from app.services.llm_service import Completion
from tests.conftest import ANSWER as BASIC
from tests.conftest import BODY

ESTIMATE, STREAM, USAGE = "/api/v1/estimate", "/api/v1/estimate/stream", "/api/v1/usage"
CALL_COST = 0.000174  # 800 input and 90 output tokens of gpt-4o-mini


@pytest.fixture
def provider_calls(monkeypatch) -> list[str]:
    """Answer every provider call, complete or streamed, and record its model."""
    calls = []

    async def fake_complete(model, system, messages, *, max_tokens, reasoning_effort=None):
        calls.append(model)
        return Completion(BASIC, "stop", 800, 90)

    def fake_stream(model, system, messages, *, max_tokens, reasoning_effort=None):
        calls.append(model)
        yield BASIC
        return Completion(BASIC, "stop", 800, 90)

    monkeypatch.setattr(llm_service.llm_wrapper, "complete", fake_complete)
    monkeypatch.setattr(llm_service.llm_wrapper, "stream", fake_stream)
    return calls


@pytest.fixture
def spent_budget(spending, monkeypatch) -> dict:
    """A budget of 1 USD that is already spent; returns the problem the API reports."""
    monkeypatch.setattr(spending, "daily_budget_usd", 1.0)
    monkeypatch.setattr(problems, "seconds_until_reset", lambda: 3600)
    budget.record_spend(1.25)
    return {
        "type": "urn:estimador-cag:problem:budget-exceeded",
        "title": "The daily budget has been reached",
        "status": 429,
        "detail": (
            "Spent 1.2500 USD today (UTC) of a daily budget of 1.0000 USD. "
            "No more calls to the model until 00:00 UTC."
        ),
    }


def _events(response) -> list[tuple[str, object]]:
    events = []
    for block in response.text.replace("\r\n", "\n").split("\n\n"):
        fields = dict(
            line.split(": ", 1) for line in block.splitlines() if ": " in line and line[0] != ":"
        )
        if "data" in fields:
            events.append((fields.get("event", "message"), json.loads(fields["data"])))
    return events


# --- cost per call -----------------------------------------------------------


def test_the_estimate_response_carries_the_cost_of_the_call(client, provider_calls):
    response = client.post(ESTIMATE, json=BODY)

    assert response.status_code == 200
    assert response.json()["cost_usd"] == CALL_COST


def test_the_done_event_carries_the_cost_of_the_call(client, provider_calls):
    event, data = _events(client.post(STREAM, json=BODY))[-1]

    assert event == "done"
    assert data["cost_usd"] == CALL_COST


def test_a_model_without_a_price_answers_with_a_null_cost(
    client, provider_calls, spending, monkeypatch
):
    monkeypatch.setattr(spending, "llm_model", "otro")

    response = client.post(ESTIMATE, json=BODY)

    assert response.status_code == 200
    assert response.json()["cost_usd"] is None


# --- GET /usage --------------------------------------------------------------


def test_usage_starts_at_zero_and_without_a_budget(client):
    response = client.get(USAGE)

    assert response.status_code == 200
    assert response.json() == {
        "day": budget.today().isoformat(),
        "spent_usd": 0,
        "budget_usd": None,
        "budget_action": "block",
        "remaining_usd": None,
    }


def test_usage_adds_up_the_calls_of_both_endpoints(client, provider_calls, spending, monkeypatch):
    monkeypatch.setattr(spending, "daily_budget_usd", 1.0)

    client.post(ESTIMATE, json=BODY)
    client.post(STREAM, json=BODY)

    body = client.get(USAGE).json()
    assert body["spent_usd"] == 2 * CALL_COST
    assert body["budget_usd"] == 1.0
    assert body["remaining_usd"] == 1.0 - 2 * CALL_COST


def test_usage_is_read_only(client):
    assert client.post(USAGE, json={"daily_budget_usd": 100}).status_code == 405


def test_the_thresholds_cannot_be_set_in_a_request(client, provider_calls, spent_budget):
    response = client.post(
        ESTIMATE, json={**BODY, "daily_budget_usd": 100, "budget_action": "warn"}
    )

    assert response.status_code == 429


# --- the budget, blocking ----------------------------------------------------


def test_a_spent_budget_is_a_429_problem_that_says_when_to_retry(
    client, provider_calls, spent_budget
):
    response = client.post(ESTIMATE, json=BODY)

    assert response.status_code == 429
    assert response.headers["content-type"] == "application/problem+json"
    assert response.headers["retry-after"] == "3600"
    assert response.json() == {**spent_budget, "instance": ESTIMATE}
    assert provider_calls == []


def test_a_spent_budget_becomes_an_error_event_in_the_stream(client, provider_calls, spent_budget):
    response = client.post(STREAM, json=BODY)

    assert response.status_code == 200
    assert _events(response) == [("error", {**spent_budget, "instance": STREAM})]
    assert provider_calls == []


def test_the_call_that_crosses_the_budget_is_answered_and_the_next_one_is_rejected(
    client, provider_calls, spending, monkeypatch
):
    monkeypatch.setattr(spending, "daily_budget_usd", CALL_COST / 2)

    assert client.post(ESTIMATE, json=BODY).status_code == 200
    assert client.post(ESTIMATE, json=BODY).status_code == 429
    assert client.get(USAGE).json()["remaining_usd"] == 0


def test_with_the_warn_action_a_spent_budget_still_answers(
    client, provider_calls, spent_budget, spending, monkeypatch
):
    monkeypatch.setattr(spending, "budget_action", "warn")

    assert client.post(ESTIMATE, json=BODY).status_code == 200
    assert _events(client.post(STREAM, json=BODY))[-1][0] == "done"
    assert len(provider_calls) == 2


def test_the_retry_after_header_counts_the_seconds_to_utc_midnight(client, spending, monkeypatch):
    monkeypatch.setattr(spending, "daily_budget_usd", 0)

    retry_after = int(client.post(ESTIMATE, json=BODY).headers["retry-after"])

    assert 1 <= retry_after <= 86400


# --- configuration -----------------------------------------------------------


def _settings(monkeypatch, **environment: str) -> Settings:
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    return Settings(_env_file=None)


def test_the_thresholds_are_off_unless_configured(monkeypatch):
    for name in ("DAILY_BUDGET_USD", "BUDGET_ACTION", "COST_ALERT_USD"):
        monkeypatch.delenv(name, raising=False)

    settings = Settings(_env_file=None)

    assert settings.daily_budget_usd is None
    assert settings.budget_action == "block"
    assert settings.cost_alert_usd is None


def test_the_thresholds_are_read_from_the_environment(monkeypatch):
    settings = _settings(
        monkeypatch, DAILY_BUDGET_USD="2.5", BUDGET_ACTION="warn", COST_ALERT_USD="0.05"
    )

    assert settings.daily_budget_usd == 2.5
    assert settings.budget_action == "warn"
    assert settings.cost_alert_usd == 0.05


def test_an_empty_threshold_is_the_same_as_no_threshold(monkeypatch):
    settings = _settings(monkeypatch, DAILY_BUDGET_USD="", COST_ALERT_USD=" ")

    assert settings.daily_budget_usd is None
    assert settings.cost_alert_usd is None


@pytest.mark.parametrize(
    ("name", "value"),
    [("DAILY_BUDGET_USD", "-1"), ("COST_ALERT_USD", "mucho"), ("BUDGET_ACTION", "ignore")],
)
def test_an_invalid_threshold_stops_the_application_from_starting(monkeypatch, name, value):
    with pytest.raises(ValueError):
        _settings(monkeypatch, **{name: value})
