"""The SSE endpoint, with the LLM service replaced by a double."""

import json

import pytest

from app.context.examples import ESTIMATION_EXAMPLES
from app.routers import estimations
from app.services.llm_service import GenerationOptions, LLMServiceError

URL = "/api/v1/estimate/stream"
ESTIMATION = ESTIMATION_EXAMPLES[0]["estimation"]
SUMMARY = {
    "model": "gpt-4o-mini",
    "provider": "openai",
    "finish_reason": "stop",
    "total_hours": 175.0,
    "input_tokens": 900,
    "output_tokens": 120,
    "latency_ms": 850,
    "cost_usd": 0.000207,
    "cache_hit": False,
    "extracted_requirements": None,
    "first_token_ms": 300,
}


class FakeStream:
    def __init__(self, deltas, error=None):
        self.deltas, self.error, self.result = deltas, error, None

    def __iter__(self):
        yield from self.deltas
        if self.error:
            raise self.error
        self.result = {"estimation": "".join(self.deltas), **SUMMARY}


@pytest.fixture
def streamed(monkeypatch):
    """Replace the LLM service and record what the endpoint passed to it."""
    calls = {}

    def fake_stream(messages, options):
        calls["messages"] = messages
        calls["options"] = options
        # Split inside lines, so some deltas carry newlines.
        return FakeStream([ESTIMATION[:70], ESTIMATION[70:200], ESTIMATION[200:]])

    monkeypatch.setattr(estimations, "stream_estimation", fake_stream)
    return calls


def _events(response) -> list[tuple[str, object]]:
    """Parse an SSE body into (event, decoded JSON data) pairs."""
    events = []
    for block in response.text.replace("\r\n", "\n").split("\n\n"):
        fields = dict(
            line.split(": ", 1) for line in block.splitlines() if ": " in line and line[0] != ":"
        )
        if "data" in fields:
            events.append((fields.get("event", "message"), json.loads(fields["data"])))
    return events


def test_streams_the_estimation_as_token_events_and_ends_with_done(client, streamed):
    response = client.post(URL, json={"transcription": "Una reunión"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _events(response)
    tokens = [data for event, data in events if event == "token"]
    assert len(tokens) == 3
    assert "".join(tokens) == ESTIMATION
    assert events[-1] == ("done", {**SUMMARY, "validation": None})
    assert [event for event, _ in events[:-1]] == ["token"] * 3


def test_sends_the_transcription_and_the_default_options(client, streamed):
    client.post(URL, json={"transcription": "Una reunión"})

    assert streamed["messages"] == [{"role": "user", "content": "Una reunión"}]
    assert streamed["options"] == GenerationOptions()


def test_sends_the_history_before_the_new_message_and_the_options(client, streamed):
    history = [
        {"role": "user", "content": "Una reunión"},
        {"role": "assistant", "content": ESTIMATION},
    ]

    client.post(
        URL,
        json={
            "transcription": "¿Y sin el dashboard?",
            "history": history,
            "preprocessing": "inline_cleaning",
            "num_examples": 5,
            "model": "gpt-4o",
            "max_tokens": 2000,
        },
    )

    assert streamed["messages"] == [*history, {"role": "user", "content": "¿Y sin el dashboard?"}]
    assert streamed["options"] == GenerationOptions(
        preprocessing="inline_cleaning", num_examples=5, model="gpt-4o", max_tokens=2000
    )


def test_done_carries_the_validation_when_asked(client, streamed):
    response = client.post(URL, json={"transcription": "Una reunión", "evaluate": True})

    validation = _events(response)[-1][1]["validation"]
    assert validation["is_valid"] is True
    assert validation["task_count"] == 5


def test_a_provider_failure_becomes_an_error_event(client, monkeypatch):
    monkeypatch.setattr(
        estimations,
        "stream_estimation",
        lambda messages, options: FakeStream(["## Estim"], LLMServiceError("provider down")),
    )

    response = client.post(URL, json={"transcription": "Una reunión"})

    assert response.status_code == 200
    assert _events(response) == [
        ("token", "## Estim"),
        (
            "error",
            {
                "type": "urn:estimador-cag:problem:llm-provider-error",
                "title": "The LLM provider could not generate the estimation",
                "status": 502,
                "detail": "provider down",
                "instance": URL,
            },
        ),
    ]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"transcription": "  "},
        {"transcription": "ok", "max_tokens": 0},
        {"transcription": "ok", "history": [{"role": "system", "content": "x"}]},
        {"transcription": "ok", "history": [{"role": "user", "content": ""}]},
    ],
)
def test_rejects_invalid_requests_before_streaming(client, streamed, body):
    assert client.post(URL, json=body).status_code == 422
    assert streamed == {}


def test_only_accepts_post(client):
    assert client.get(URL).status_code == 405
