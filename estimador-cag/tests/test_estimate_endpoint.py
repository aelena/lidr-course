import pytest

from app.context.examples import ESTIMATION_EXAMPLES
from app.routers import estimations
from app.services.llm_service import GenerationOptions, LLMServiceError, build_system_prompt

URL = "/api/v1/estimate"
EXAMPLE = ESTIMATION_EXAMPLES[0]
RESULT = {
    "estimation": EXAMPLE["estimation"],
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
}


@pytest.fixture
def generated(monkeypatch):
    """Replace the LLM service and record what the endpoint passed to it."""
    calls = {}

    async def fake_generate(transcription, options):
        calls["transcription"] = transcription
        calls["options"] = options
        return dict(RESULT)

    monkeypatch.setattr(estimations, "generate_estimation", fake_generate)
    return calls


def test_returns_the_generated_estimation(client, generated):
    response = client.post(URL, json={"transcription": EXAMPLE["meeting_summary"]})

    assert response.status_code == 200
    assert response.json() == {**RESULT, "validation": None}
    assert generated["transcription"] == EXAMPLE["meeting_summary"]
    assert generated["options"] == GenerationOptions()


def test_passes_the_generation_options_to_the_service(client, generated):
    client.post(
        URL,
        json={
            "transcription": "Una reunión",
            "preprocessing": "two_phase",
            "example_format": "json",
            "num_examples": 1,
            "use_examples": False,
            "model": "gpt-4o",
            "max_tokens": 2000,
            "reasoning_effort": "high",
        },
    )

    assert generated["options"] == GenerationOptions(
        preprocessing="two_phase",
        example_format="json",
        num_examples=1,
        use_examples=False,
        model="gpt-4o",
        max_tokens=2000,
        reasoning_effort="high",
    )


def test_includes_the_validation_when_asked(client, generated):
    response = client.post(URL, json={"transcription": "Una reunión", "evaluate": True})

    validation = response.json()["validation"]
    assert validation["is_valid"] is True
    assert validation["task_count"] == 5
    assert validation["issues"] == []


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"transcription": ""},
        {"transcription": "   "},
        {"transcription": 42},
        {"transcription": "ok", "preprocessing": "magic"},
        {"transcription": "ok", "example_format": "yaml"},
        {"transcription": "ok", "num_examples": -1},
        {"transcription": "ok", "max_tokens": 0},
        {"transcription": "ok", "reasoning_effort": "extreme"},
    ],
)
def test_rejects_invalid_requests(client, generated, body):
    assert client.post(URL, json=body).status_code == 422
    assert generated == {}


def test_a_provider_failure_is_a_502_problem(client, monkeypatch):
    async def failing_generate(transcription, options):
        raise LLMServiceError("provider down")

    monkeypatch.setattr(estimations, "generate_estimation", failing_generate)

    response = client.post(URL, json={"transcription": "Una reunión"})

    assert response.status_code == 502
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json() == {
        "type": "urn:estimador-cag:problem:llm-provider-error",
        "title": "The LLM provider could not generate the estimation",
        "status": 502,
        "detail": "provider down",
        "instance": URL,
    }


def test_only_accepts_post(client):
    assert client.get(URL).status_code == 405


def test_context_shows_the_default_system_prompt_and_its_examples(client):
    response = client.get("/api/v1/context")

    assert response.status_code == 200
    body = response.json()
    assert (body["provider"], body["model"]) == ("openai", "gpt-4o-mini")
    assert body["system_prompt"] == build_system_prompt()
    assert [example["estimation"] for example in body["examples"]] == [
        example["estimation"] for example in ESTIMATION_EXAMPLES[:3]
    ]
    assert body["examples"][0]["total_hours"] == 175
    assert body["examples"][0]["total_cost_eur"] == 8850
    assert all(example["estimation"] in body["system_prompt"] for example in body["examples"])
