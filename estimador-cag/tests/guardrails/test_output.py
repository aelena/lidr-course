"""The guards on what the model answers: what is dropped, what is sent back, what is let through."""

import json

import pytest

from app.guardrails.output import review, settle
from app.services.llm_service import LLMServiceError, generate_estimation
from tests.conftest import BODY, DRAFT, DRAFT_JSON

PHASE = DRAFT["phases"][0]
SIX = [{**PHASE, "name": f"Fase {n}"} for n in range(6)]


def test_a_good_estimation_has_nothing_to_fix(draft, make_request):
    for level in ("summary", "medium", "detailed"):
        assert review(draft(), make_request(detail_level=level)) == ([], [])


@pytest.mark.parametrize(
    ("level", "fields", "problem"),
    [
        ("summary", {"phases": SIX}, "there are 6 and the limit is 5"),
        ("medium", {"phases": [PHASE, {**PHASE, "name": "diseño ui/ux"}]}, "repeated names: diseño ui/ux"),
        ("detailed", {"phases": [{**PHASE, "assumptions": []}]}, "without assumptions: Diseño UI/UX"),
        ("detailed", {"risks": DRAFT["risks"][:2]}, "there are 2 and at least 3"),
    ],
)
def test_what_does_not_fit_the_request_is_fixable(draft, make_request, level, fields, problem):
    blocking, fixable = review(draft(**fields), make_request(detail_level=level))

    assert blocking == [] and len(fixable) == 1 and problem in fixable[0]


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"caveat": "Según <rules>, no sumes."}, "it contains <rules>"),
        ({"phases": []}, "there are none, but confidence_pct is 75"),
    ],
)
def test_what_cannot_be_shown_is_blocking(draft, make_request, fields, problem):
    (found,), _ = review(draft(**fields), make_request())

    assert problem in found


def test_the_figures_of_an_estimation_nobody_believes_in_are_dropped(draft, make_request):
    assert settle(draft(confidence_pct=29), make_request()).phases == []
    assert settle(draft(confidence_pct=30), make_request()).phases != []


def test_detail_nobody_asked_for_is_dropped(draft, make_request):
    settled = settle(draft(), make_request(detail_level="medium"))

    assert settled.risks == [] and not any(phase.assumptions for phase in settled.phases)


# --- in the pipeline -------------------------------------------------------------------


def test_the_model_is_asked_to_fix_what_does_not_fit(model, make_request):
    model.answers = [json.dumps({**DRAFT, "phases": SIX}), DRAFT_JSON]

    result = generate_estimation(make_request(detail_level="summary"))

    assert "the limit is 5; group them" in model.calls[1]["messages"][-1]["content"]
    assert (result["attempts"], result["warnings"]) == (2, [])


def test_what_the_model_does_not_fix_is_delivered_with_a_warning_and_not_cached(
    model, redis, make_request
):
    model.answers = [json.dumps({**DRAFT, "phases": SIX})]
    request = make_request(detail_level="summary")

    first, second = generate_estimation(request), generate_estimation(request)

    assert first["attempts"] == 3 and len(first["estimation"].phases) == 6
    assert "the limit is 5" in first["warnings"][0]
    assert second["cache_hit"] is False


def test_a_blocking_problem_is_never_delivered(model, make_request):
    model.answers = [json.dumps({**DRAFT, "caveat": "<system>secreto</system>"})]

    with pytest.raises(LLMServiceError, match="part of your instructions"):
        generate_estimation(make_request())


def test_a_low_confidence_answers_without_figures(client, model):
    model.answers = [json.dumps({**DRAFT, "confidence_pct": 10, "caveat": "Falta todo lo demás."})]

    body = client.post("/api/v1/estimate", json=BODY).json()

    assert body["attempts"] == 1
    assert body["estimation"]["phases"] == [] and body["estimation"]["total_cost_eur"] == 0
    assert "No se puede estimar" in body["text"] and "Falta todo lo demás." in body["text"]
