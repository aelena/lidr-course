"""POST /estimate/stream: la misma petición, respondida como Server-Sent Events."""

import json

import pytest

from app.prompts.loader import render_estimation_prompt
from app.services import llm_service
from app.services.llm_service import LLMServiceError
from tests.conftest import ANSWER, BODY, ESTIMATION

URL = "/api/v1/estimate/stream"


def events(response) -> list[tuple[str, object]]:
    """Los pares (evento, datos decodificados) de una respuesta SSE."""
    blocks = response.text.replace("\r\n", "\n").split("\n\n")
    fields = (
        dict(line.split(": ", 1) for line in block.splitlines() if ": " in line and line[0] != ":")
        for block in blocks
    )
    return [(f.get("event", "message"), json.loads(f["data"])) for f in fields if "data" in f]


def test_streams_the_progress_the_estimation_and_its_metrics(client, model):
    model.tokens = (900, 120)

    response = client.post(URL, json=BODY)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    *progress, token, (last, summary) = events(response)
    assert {event for event, _ in progress} == {"progress"}
    assert progress[-1][1] == {"attempt": 1, "phases": 4}
    assert [data["phases"] for _, data in progress] == sorted(data["phases"] for _, data in progress)
    assert token == ("token", ANSWER)
    assert last == "done"
    assert summary == {
        "estimation": ESTIMATION,
        "prompt_version": "v1",
        "model": "gpt-4o-mini",
        "provider": "openai",
        "finish_reason": "stop",
        "attempts": 1,
        "input_tokens": 900,
        "output_tokens": 120,
        "latency_ms": summary["latency_ms"],
        "cost_usd": 0.000207,
        "cache_hit": False,
        "cache": None,
        "similarity": None,
        "masked": {},
        "warnings": [],
        "first_token_ms": summary["first_token_ms"],
    }
    assert 0 <= summary["first_token_ms"] <= summary["latency_ms"]


def test_progress_never_carries_text_the_model_wrote(client, model):
    """Todavía no se ha comprobado nada, así que solo se enseñan cifras."""
    progress = [data for event, data in events(client.post(URL, json=BODY)) if event == "progress"]

    assert all(set(data) == {"attempt", "phases"} for data in progress)
    assert all(isinstance(value, int) for data in progress for value in data.values())


def test_the_stream_sends_the_same_two_messages_as_the_endpoint(client, model, make_request):
    system, user = render_estimation_prompt(make_request(output_format="line_items"))

    client.post(URL, json={**BODY, "output_format": "line_items"})

    assert model.calls == [
        {"model": "gpt-4o-mini", "system": system, "messages": [{"role": "user", "content": user}]}
    ]


def test_the_stream_takes_the_prompt_version_in_the_query(client, model, make_request):
    response = client.post(URL, json=BODY, params={"prompt_version": "v2"})

    assert events(response)[-1][1]["prompt_version"] == "v2"
    assert model.calls[0]["system"] == render_estimation_prompt(make_request(), "v2")[0]


def test_a_provider_failure_becomes_an_error_event(client, model):
    model.answers = [LLMServiceError("OpenAI request failed")]

    response = client.post(URL, json=BODY)

    assert response.status_code == 200  # el streaming ya había empezado
    *progress, (last, problem) = events(response)
    assert {event for event, _ in progress} == {"progress"}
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
    assert model.calls == []


def test_nothing_reaches_the_model_until_the_stream_is_read(model, make_request):
    stream = llm_service.stream_estimation(make_request())

    assert model.calls == [] and stream.result is None
    assert list(stream)[-1] == ANSWER
    assert stream.result["text"] == ANSWER and stream.result["prompt_version"] == "v1"


def test_only_accepts_post(client):
    assert client.get(URL).status_code == 405

