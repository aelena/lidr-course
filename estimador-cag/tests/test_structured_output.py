"""Hacer que el modelo cumpla el contrato: una respuesta que no encaja se le devuelve."""

import json

import pytest

from app.services import budget
from app.services.llm_service import LLMServiceError, Progress, generate_estimation, stream_estimation
from tests.conftest import ANSWER, BODY, DRAFT, DRAFT_JSON

BROKEN = json.dumps({**DRAFT, "title": "", "weeks_min": "pronto"})
CALL_COST = 0.000174  # 800 tokens de entrada y 90 de salida de gpt-4o-mini


def test_a_good_answer_is_asked_for_once(model, make_request):
    result = generate_estimation(make_request())

    assert len(model.calls) == result["attempts"] == 1
    assert result["text"] == ANSWER and result["estimation"].total_cost_eur == 12900


def test_a_rejected_answer_goes_back_with_everything_that_is_wrong(model, make_request):
    model.answers = [BROKEN, DRAFT_JSON]

    result = generate_estimation(make_request())

    first, second = model.calls
    question, answer, correction = second["messages"]
    assert [question] == first["messages"] and second["system"] == first["system"]
    assert answer == {"role": "assistant", "content": BROKEN}
    assert correction["role"] == "user"
    assert "- title: " in correction["content"] and "- weeks_min: " in correction["content"]
    assert (result["attempts"], result["text"]) == (2, ANSWER)


def test_every_attempt_is_paid_for(model, make_request):
    model.answers = [BROKEN, DRAFT_JSON]

    result = generate_estimation(make_request())

    assert (result["input_tokens"], result["output_tokens"]) == (1600, 180)
    assert result["cost_usd"] == budget.spent_today() == 2 * CALL_COST


@pytest.mark.parametrize(("repairs", "attempts"), [(0, 1), (2, 3)])
def test_the_model_is_given_up_after_the_configured_corrections(
    model, make_request, spending, monkeypatch, repairs, attempts
):
    monkeypatch.setattr(spending, "llm_repairs", repairs)
    model.answers = [BROKEN]

    with pytest.raises(LLMServiceError, match=f"no usable estimation in {attempts} attempts: title"):
        generate_estimation(make_request())

    assert len(model.calls) == attempts
    assert budget.spent_today() == pytest.approx(attempts * CALL_COST)


@pytest.mark.parametrize("useless", ["", "  \n", "Lo siento, no puedo ayudarte.", "[]"])
def test_an_answer_that_is_not_the_json_is_a_provider_failure(client, model, useless):
    model.answers = [useless]

    response = client.post("/api/v1/estimate", json=BODY)

    assert response.status_code == 502
    assert response.json()["type"] == "urn:estimador-cag:problem:llm-provider-error"
    assert all(call["messages"][-1]["content"] for call in model.calls)


def test_an_answer_cut_off_at_the_limit_is_asked_to_be_briefer(model, make_request):
    model.answers, model.finish_reason = [DRAFT_JSON[:150], DRAFT_JSON], "length"

    generate_estimation(make_request())

    assert "be briefer" in model.calls[1]["messages"][-1]["content"]


def test_a_code_fence_around_the_json_is_forgiven(model, make_request):
    model.answers = [f"```json\n{DRAFT_JSON}\n```"]

    assert generate_estimation(make_request())["attempts"] == 1


def test_the_stream_shows_progress_per_attempt_and_one_text(model, make_request):
    model.answers = [BROKEN, DRAFT_JSON]

    *progress, text = stream_estimation(make_request())

    assert text == ANSWER
    assert {step.attempt for step in progress} == {1, 2}
    assert progress[-1] == Progress(attempt=2, phases=4)
