"""La cache de respuestas: su clave, su almacén y qué supone un acierto para una petición."""

from types import SimpleNamespace

import pytest
from redis import ConnectionError as RedisConnectionError

from app.schemas.estimation import EstimationRequest
from app.services import budget, cache, llm_service
from app.services.cache import cache_key
from app.services.llm_service import LLMServiceError, stream_estimation
from tests.conftest import ANSWER as BASIC
from tests.conftest import BODY, DRAFT_JSON

QUESTION = [{"role": "user", "content": "Una reunión"}]
FOLLOW_UP = [
    *QUESTION,
    {"role": "assistant", "content": BASIC},
    {"role": "user", "content": "¿Y sin el panel de administración?"},
]
KEY = cache_key("Sistema", QUESTION, "gpt-4o-mini", max_tokens=500, reasoning_effort=None)


# --- la clave ------------------------------------------------------------------


def test_the_same_question_has_the_same_key():
    again = cache_key("Sistema", list(QUESTION), "gpt-4o-mini", reasoning_effort=None, max_tokens=500)

    assert again == KEY
    assert KEY.startswith("estimation:")


@pytest.mark.parametrize(
    "other",
    [
        cache_key("Otro sistema", QUESTION, "gpt-4o-mini", max_tokens=500, reasoning_effort=None),
        cache_key("Sistema", FOLLOW_UP, "gpt-4o-mini", max_tokens=500, reasoning_effort=None),
        cache_key("Sistema", QUESTION, "gpt-4o", max_tokens=500, reasoning_effort=None),
        cache_key("Sistema", QUESTION, "gpt-4o-mini", max_tokens=501, reasoning_effort=None),
        cache_key("Sistema", QUESTION, "gpt-4o-mini", max_tokens=500, reasoning_effort="high"),
    ],
    ids=["system prompt", "conversation", "model", "max_tokens", "reasoning_effort"],
)
def test_anything_sent_to_the_model_changes_the_key(other):
    assert other != KEY


def test_the_same_follow_up_in_another_conversation_is_another_key():
    other_conversation = [QUESTION[0], {"role": "assistant", "content": "Otra"}, FOLLOW_UP[-1]]

    assert cache_key("Sistema", FOLLOW_UP, "m") != cache_key("Sistema", other_conversation, "m")


# --- el almacén ------------------------------------------------------------------


def test_an_answer_is_read_back_and_expires(redis, spending, monkeypatch):
    monkeypatch.setattr(spending, "cache_ttl_seconds", 60)

    cache.write(KEY, {"text": "Hola", "finish_reason": "stop"})

    assert cache.read(KEY) == {"text": "Hola", "finish_reason": "stop"}
    assert 0 < redis.ttl(KEY) <= 60


def test_an_unknown_key_is_a_miss(redis):
    assert cache.read(KEY) is None


def test_without_redis_nothing_is_cached():
    cache.write(KEY, {"text": "Hola"})

    assert cache.read(KEY) is None


def test_a_redis_that_is_down_is_a_miss_not_an_error(monkeypatch):
    def down(*args, **kwargs):
        raise RedisConnectionError("connection refused")

    monkeypatch.setattr(cache, "get_redis", lambda: SimpleNamespace(get=down, setex=down))

    cache.write(KEY, {"text": "Hola"})
    assert cache.read(KEY) is None


# --- una petición que acierta en la cache ----------------------------------------


def _generate(**fields) -> dict:
    return llm_service.generate_estimation(EstimationRequest(**{**BODY, **fields}))


def _stream(**fields) -> tuple[list[str], dict]:
    stream = stream_estimation(EstimationRequest(**{**BODY, **fields}))
    return list(stream), stream.result


def test_the_second_identical_request_does_not_call_the_model(redis, model):
    first, second = _generate(), _generate()

    assert len(model.calls) == 1
    assert (first["cache_hit"], second["cache_hit"]) == (False, True)
    assert second["text"] == first["text"]
    assert (second["model"], second["finish_reason"]) == ("gpt-4o-mini", "stop")


def test_a_cached_answer_has_no_tokens_and_costs_nothing(redis, model):
    first, second = _generate(), _generate()

    assert (second["input_tokens"], second["output_tokens"], second["cost_usd"]) == (0, 0, 0.0)
    assert budget.spent_today() == first["cost_usd"]


def test_a_spent_budget_does_not_stop_an_answer_that_costs_nothing(redis, model, spending, monkeypatch):
    _generate()
    monkeypatch.setattr(spending, "daily_budget_usd", 0)

    assert _generate()["cache_hit"] is True


def test_a_different_description_calls_the_model_again(redis, model):
    _generate()
    other = _generate(description="Una intranet para gestionar las vacaciones de la plantilla.")

    assert len(model.calls) == 2
    assert other["cache_hit"] is False


@pytest.mark.parametrize(
    "choice",
    [{"project_type": "web_saas"}, {"detail_level": "detailed"}, {"output_format": "narrative"}],
    ids=lambda choice: next(iter(choice)),
)
def test_a_change_of_any_choice_calls_the_model_again(redis, model, choice):
    _generate()
    other = _generate(**choice)

    assert len(model.calls) == 2
    assert other["cache_hit"] is False


def test_another_version_of_the_prompt_calls_the_model_again(redis, model):
    request = EstimationRequest(**BODY)
    llm_service.generate_estimation(request, "v1")
    other = llm_service.generate_estimation(request, "v2")
    again = llm_service.generate_estimation(request, "v2")

    assert len(model.calls) == 2
    assert (other["cache_hit"], again["cache_hit"]) == (False, True)
    assert (other["prompt_version"], again["prompt_version"]) == ("v2", "v2")


def test_an_answer_that_never_holds_up_is_not_cached(redis, model):
    model.answers = ["{}"]
    with pytest.raises(LLMServiceError):
        _generate()
    model.answers = [DRAFT_JSON]

    assert _generate()["cache_hit"] is False


def test_a_corrected_answer_is_cached_under_the_original_question(redis, model):
    model.answers = ["{}", DRAFT_JSON]

    first, second = _generate(), _generate()

    assert (first["attempts"], second["attempts"]) == (2, 0)
    assert second["cache_hit"] is True and second["text"] == first["text"]


def test_a_new_shape_of_the_answer_is_another_question(redis, model, monkeypatch):
    """Así, nada guardado con un esquema antiguo se lee nunca con uno nuevo."""
    _generate()
    monkeypatch.setattr(llm_service.Estimation, "model_json_schema", lambda: {"version": 2})

    assert _generate()["cache_hit"] is False


def test_a_cached_stream_arrives_in_one_piece(redis, model):
    _, first = _stream()
    deltas, second = _stream()

    assert len(model.calls) == 1
    assert deltas == [BASIC]  # sin progreso: no hay nadie escribiendo
    assert (first["cache_hit"], second["cache_hit"]) == (False, True)
    assert second["first_token_ms"] is not None


def test_the_endpoint_and_the_stream_share_the_cache(redis, model):
    _generate()
    _, streamed = _stream()

    assert len(model.calls) == 1
    assert streamed["cache_hit"] is True


def test_without_redis_every_request_calls_the_model(model):
    _generate()
    second = _generate()

    assert len(model.calls) == 2
    assert second["cache_hit"] is False


def test_the_endpoint_reports_the_cache_hit(client, redis, model):
    client.post("/api/v1/estimate", json=BODY)
    response = client.post("/api/v1/estimate", json=BODY)

    assert response.json()["cache_hit"] is True
    assert len(model.calls) == 1
