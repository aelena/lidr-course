"""POST /estimate: a typed request in, the estimation and the prompt version out."""

import pytest

from app.prompts.loader import render_estimation_prompt
from app.routers import estimations
from app.services import llm_service
from app.services.llm_service import Completion, LLMServiceError
from tests.conftest import ANSWER, BODY

URL = "/api/v1/estimate"
RESULT = {
    "text": ANSWER,
    "prompt_version": "v1",
    "model": "gpt-4o-mini",
    "provider": "openai",
    "finish_reason": "stop",
    "input_tokens": 900,
    "output_tokens": 120,
    "latency_ms": 850,
    "cost_usd": 0.000207,
    "cache_hit": False,
}


@pytest.fixture
def generated(monkeypatch):
    """Replace the LLM service and record what the endpoint passed to it."""
    calls = []

    async def fake_generate(request, version):
        calls.append((request, version))
        return dict(RESULT)

    monkeypatch.setattr(estimations, "generate_estimation", fake_generate)
    return calls


@pytest.fixture
def model(monkeypatch):
    """Run the real service, with the wrapper answering; records what reaches the model."""
    calls = []

    async def fake_complete(model, system, messages, *, max_tokens, reasoning_effort=None):
        calls.append({"model": model, "system": system, "messages": messages})
        return Completion(ANSWER, "stop", 900, 120)

    monkeypatch.setattr(llm_service.llm_wrapper, "complete", fake_complete)
    return calls


# --- the contract ----------------------------------------------------------------


def test_returns_the_estimation_and_the_version_of_its_prompt(client, generated, make_request):
    response = client.post(URL, json=BODY)

    assert response.status_code == 200
    assert response.json() == RESULT
    assert generated == [(make_request(), "v1")]


@pytest.mark.parametrize("field", BODY)
def test_every_field_of_the_request_is_required(client, generated, field):
    response = client.post(URL, json={key: value for key, value in BODY.items() if key != field})

    assert response.status_code == 422
    assert response.json()["errors"][0]["pointer"] == f"/{field}"
    assert generated == []


@pytest.mark.parametrize(
    "invalid",
    [
        {"description": "Muy corta"},
        {"description": "x" * 2001},
        {"description": " " * 50},
        {"project_type": "MOBILE_APP"},
        {"detail_level": "exhaustive"},
        {"output_format": "json"},
    ],
    ids=lambda invalid: f"{next(iter(invalid))}={str(next(iter(invalid.values())))[:12]!r}",
)
def test_rejects_a_request_outside_the_contract(client, generated, invalid):
    response = client.post(URL, json={**BODY, **invalid})

    assert response.status_code == 422
    assert response.json()["errors"][0]["pointer"] == f"/{next(iter(invalid))}"
    assert generated == []


def test_only_accepts_post(client):
    assert client.get(URL).status_code == 405


def test_the_openapi_document_lists_the_choices_of_each_field(client):
    schemas = client.get("/openapi.json").json()["components"]["schemas"]

    assert schemas["ProjectType"]["enum"] == [
        "mobile_app",
        "web_saas",
        "internal_tool",
        "data_pipeline",
    ]
    assert schemas["DetailLevel"]["enum"] == ["summary", "medium", "detailed"]
    assert schemas["OutputFormat"]["enum"] == ["phases_table", "line_items", "narrative"]
    assert set(schemas["EstimationResponse"]["required"]) >= {"text", "prompt_version"}


# --- what reaches the model --------------------------------------------------------


def test_the_prompt_travels_as_a_system_and_a_user_message(client, model, make_request):
    system, user = render_estimation_prompt(make_request())

    response = client.post(URL, json=BODY)

    assert response.status_code == 200
    assert model == [
        {
            "model": "gpt-4o-mini",
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
    ]


def test_the_description_is_only_in_the_user_message(client, model):
    client.post(URL, json=BODY)

    (call,) = model
    assert BODY["description"] not in call["system"]
    assert BODY["description"] in call["messages"][0]["content"]


def test_the_choices_of_the_request_shape_the_system_message(client, model):
    client.post(URL, json={**BODY, "output_format": "narrative", "detail_level": "detailed"})

    system = model[0]["system"]
    assert '"narrative" layout' in system and "phases_table" not in system
    assert "assumptions per phase" in system


def test_the_response_reports_what_the_call_cost(client, model):
    body = client.post(URL, json=BODY).json()

    assert body["text"] == ANSWER
    assert (body["model"], body["provider"], body["finish_reason"]) == ("gpt-4o-mini", "openai", "stop")
    assert (body["input_tokens"], body["output_tokens"]) == (900, 120)
    assert body["cost_usd"] == 0.000207
    assert body["cache_hit"] is False


def test_a_truncated_estimation_is_returned_with_its_finish_reason(client, monkeypatch):
    async def truncated(model, system, messages, *, max_tokens, reasoning_effort=None):
        return Completion(ANSWER[:80], "length", 900, 4096)

    monkeypatch.setattr(llm_service.llm_wrapper, "complete", truncated)

    response = client.post(URL, json=BODY)

    assert response.status_code == 200
    assert response.json()["finish_reason"] == "length"


def test_reference_projects_reach_the_model_in_the_user_message(client, model):
    references = [{"name": "Portal de socios", "hours": 180, "cost_eur": 9900}]

    response = client.post(URL, json={**BODY, "reference_projects": references})

    assert response.status_code == 200
    assert "- Portal de socios: 180 hours, 9.900 EUR" in model[0]["messages"][0]["content"]
    assert "Portal de socios" not in model[0]["system"]


def test_an_invalid_reference_project_is_pointed_at(client, model):
    references = [{"name": "Portal de socios", "hours": 180, "cost_eur": 9900}, {"name": "Otro"}]

    response = client.post(URL, json={**BODY, "reference_projects": references})

    assert response.status_code == 422
    assert [error["pointer"] for error in response.json()["errors"]] == [
        "/reference_projects/1/hours",
        "/reference_projects/1/cost_eur",
    ]
    assert model == []


# --- the version of the prompt -----------------------------------------------------


def test_the_prompt_version_is_chosen_in_the_query(client, model, make_request):
    system, user = render_estimation_prompt(make_request(), "v2")

    response = client.post(URL, json=BODY, params={"prompt_version": "v2"})

    assert response.json()["prompt_version"] == "v2"
    assert (model[0]["system"], model[0]["messages"][0]["content"]) == (system, user)


def test_without_a_version_the_prompt_is_v1(client, model, make_request):
    client.post(URL, json=BODY)

    assert model[0]["system"] == render_estimation_prompt(make_request(), "v1")[0]


@pytest.mark.parametrize("path", [URL, f"{URL}/stream"])
@pytest.mark.parametrize("version", ["v9", "", "../v1", "V1"])
def test_an_unknown_prompt_version_is_rejected_before_any_call(client, model, path, version):
    response = client.post(path, json=BODY, params={"prompt_version": version})

    assert response.status_code == 422
    assert response.json()["errors"][0]["pointer"] == "/query/prompt_version"
    assert model == []


def test_the_openapi_document_lists_the_prompt_versions(client):
    parameters = client.get("/openapi.json").json()["paths"][URL]["post"]["parameters"]

    (version,) = [p for p in parameters if p["name"] == "prompt_version"]
    assert version["in"] == "query" and not version["required"]
    assert "PromptVersion" in str(version["schema"])


# --- failures ----------------------------------------------------------------------


def test_a_provider_failure_is_a_502_problem(client, monkeypatch):
    async def failing(request, version):
        raise LLMServiceError("OpenAI request failed")

    monkeypatch.setattr(estimations, "generate_estimation", failing)

    response = client.post(URL, json=BODY)

    assert response.status_code == 502
    assert response.json()["type"] == "urn:estimador-cag:problem:llm-provider-error"
    assert "OpenAI request failed" in response.json()["detail"]


def test_an_empty_answer_is_a_provider_failure(client, monkeypatch):
    async def empty(model, system, messages, *, max_tokens, reasoning_effort=None):
        return Completion("  \n", "stop", 900, 0)

    monkeypatch.setattr(llm_service.llm_wrapper, "complete", empty)

    assert client.post(URL, json=BODY).status_code == 502


# --- GET /context --------------------------------------------------------------------

CONTEXT = "/api/v1/context"


def test_the_context_shows_the_system_message_of_the_given_choices(client, make_request):
    choices = {"project_type": "data_pipeline", "detail_level": "summary", "output_format": "narrative"}
    system, _ = render_estimation_prompt(make_request(**choices))

    body = client.get(CONTEXT, params=choices).json()

    assert body["system_prompt"] == system
    assert (body["prompt_version"], body["prompt_versions"][0]) == ("v1", "v1")
    assert (body["provider"], body["model"]) == ("openai", "gpt-4o-mini")


def test_the_context_has_default_choices_and_lists_the_examples(client):
    body = client.get(CONTEXT).json()

    assert '"phases_table" layout' in body["system_prompt"]
    assert body["examples"][0] == {
        "title": "Plataforma de Gestión de Inventario",
        "description": body["examples"][0]["description"],
        "total_hours": 175,
        "total_cost_eur": 8850,
    }
    assert all(example["description"] in body["system_prompt"] for example in body["examples"])


def test_the_context_of_another_version_shows_its_prompt_and_its_examples(client, make_request):
    choices = {key: value for key, value in BODY.items() if key != "description"}

    body = client.get(CONTEXT, params={**choices, "prompt_version": "v2"}).json()

    assert body["system_prompt"] == render_estimation_prompt(make_request(), "v2")[0]
    assert (body["prompt_version"], body["prompt_versions"]) == ("v2", ["v1", "v2"])
    assert [example["title"] for example in body["examples"]] == [
        "Cuadro de Mando de Operaciones Logísticas",
        "Migración a Web de la Aplicación de Gestión de Expedientes",
    ]


def test_the_context_calls_no_model(client, model):
    assert client.get(CONTEXT).status_code == 200
    assert model == []
