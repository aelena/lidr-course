"""POST /estimate/stream: the same request, answered as Server-Sent Events."""

import json

import pytest

from app.prompts.loader import render_estimation_prompt
from app.services import llm_service
from app.services.llm_service import Completion, LLMServiceError
from tests.conftest import ANSWER, BODY

URL = "/api/v1/estimate/stream"
PIECES = [ANSWER[:40], ANSWER[40:200], ANSWER[200:]]


def events(response) -> list[tuple[str, object]]:
    """The (event, decoded data) pairs of an SSE response."""
    blocks = response.text.replace("\r\n", "\n").split("\n\n")
    fields = (
        dict(line.split(": ", 1) for line in block.splitlines() if ": " in line and line[0] != ":")
        for block in blocks
    )
    return [(f.get("event", "message"), json.loads(f["data"])) for f in fields if "data" in f]


@pytest.fixture
def model(monkeypatch):
    """The wrapper streams PIECES; records what reaches the model. `fail` breaks it halfway."""
    state = {"calls": [], "fail": None, "finish_reason": "stop"}

    def fake_stream(model, system, messages, *, max_tokens, reasoning_effort=None):
        state["calls"].append({"model": model, "system": system, "messages": messages})
        yield PIECES[0]
        if state["fail"]:
            raise state["fail"]
        yield from PIECES[1:]
        return Completion(ANSWER, state["finish_reason"], 900, 120)

    monkeypatch.setattr(llm_service.llm_wrapper, "stream", fake_stream)
    return state


def test_streams_the_estimation_as_token_events_and_ends_with_done(client, model):
    response = client.post(URL, json=BODY)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    *tokens, (last, summary) = events(response)
    assert tokens == [("token", piece) for piece in PIECES]
    assert last == "done"
    assert summary == {
        "prompt_version": "v1",
        "model": "gpt-4o-mini",
        "provider": "openai",
        "finish_reason": "stop",
        "input_tokens": 900,
        "output_tokens": 120,
        "latency_ms": summary["latency_ms"],
        "cost_usd": 0.000207,
        "cache_hit": False,
        "first_token_ms": summary["first_token_ms"],
    }
    assert 0 <= summary["first_token_ms"] <= summary["latency_ms"]


def test_the_stream_sends_the_same_two_messages_as_the_endpoint(client, model, make_request):
    system, user = render_estimation_prompt(make_request(output_format="line_items"))

    client.post(URL, json={**BODY, "output_format": "line_items"})

    assert model["calls"] == [
        {"model": "gpt-4o-mini", "system": system, "messages": [{"role": "user", "content": user}]}
    ]


def test_the_stream_takes_the_prompt_version_in_the_query(client, model, make_request):
    response = client.post(URL, json=BODY, params={"prompt_version": "v2"})

    assert events(response)[-1][1]["prompt_version"] == "v2"
    assert model["calls"][0]["system"] == render_estimation_prompt(make_request(), "v2")[0]


def test_a_truncated_stream_says_so_in_done(client, model):
    model["finish_reason"] = "length"

    assert events(client.post(URL, json=BODY))[-1][1]["finish_reason"] == "length"


def test_a_provider_failure_becomes_an_error_event(client, model):
    model["fail"] = LLMServiceError("OpenAI request failed")

    response = client.post(URL, json=BODY)

    assert response.status_code == 200  # the stream had already started
    first, (last, problem) = events(response)
    assert first == ("token", PIECES[0])
    assert last == "error"
    assert problem["type"] == "urn:estimador-cag:problem:llm-provider-error"
    assert (problem["status"], problem["instance"]) == (502, URL)
    assert "OpenAI request failed" in problem["detail"]


@pytest.mark.parametrize(
    "body",
    [{}, {**BODY, "description": "Muy corta"}, {**BODY, "project_type": "blockchain"}],
    ids=["empty", "short description", "unknown project type"],
)
def test_rejects_invalid_requests_before_streaming(client, model, body):
    response = client.post(URL, json=body)

    assert response.status_code == 422
    assert response.headers["content-type"] == "application/problem+json"
    assert model["calls"] == []


def test_nothing_reaches_the_model_until_the_stream_is_read(model, make_request):
    stream = llm_service.stream_estimation(make_request())

    assert model["calls"] == [] and stream.result is None
    assert "".join(stream) == ANSWER
    assert stream.result["text"] == ANSWER and stream.result["prompt_version"] == "v1"


def test_an_empty_stream_is_an_error(monkeypatch, make_request):
    def empty(model, system, messages, *, max_tokens, reasoning_effort=None):
        yield " "
        return Completion(" ", "stop", 900, 0)

    monkeypatch.setattr(llm_service.llm_wrapper, "stream", empty)

    with pytest.raises(LLMServiceError, match="empty estimation"):
        list(llm_service.stream_estimation(make_request()))


def test_only_accepts_post(client):
    assert client.get(URL).status_code == 405

