"""The answer cache: its key, its storage, and what a hit means for a request."""

import asyncio
from types import SimpleNamespace

import pytest
from redis import ConnectionError as RedisConnectionError

from app.context.examples import ESTIMATION_EXAMPLES
from app.services import budget, cache, llm_service, llm_wrapper
from app.services.cache import cache_key
from app.services.llm_service import GenerationOptions, stream_estimation

BASIC = ESTIMATION_EXAMPLES[0]["estimation"]
QUESTION = [{"role": "user", "content": "Una reunión"}]
FOLLOW_UP = [
    *QUESTION,
    {"role": "assistant", "content": BASIC},
    {"role": "user", "content": "¿Y sin el panel de administración?"},
]
KEY = cache_key("Sistema", QUESTION, "gpt-4o-mini", max_tokens=500, reasoning_effort=None)


# --- the key -------------------------------------------------------------------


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


# --- the storage -----------------------------------------------------------------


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


# --- a request that hits the cache -----------------------------------------------


@pytest.fixture
def model_calls(monkeypatch):
    """LiteLLM answers `answer["text"]` and counts the calls that reach it."""
    calls, answer = [], {"text": BASIC, "finish_reason": "stop"}
    usage = SimpleNamespace(prompt_tokens=800, completion_tokens=90)

    async def fake_acompletion(**request):
        calls.append(request)
        message = SimpleNamespace(content=answer["text"])
        choice = SimpleNamespace(message=message, finish_reason=answer["finish_reason"])
        return SimpleNamespace(choices=[choice], usage=usage, model="gpt-4o-mini")

    def fake_completion(**request):
        calls.append(request)
        delta = SimpleNamespace(content=answer["text"])
        text = SimpleNamespace(delta=delta, finish_reason=None)
        end = SimpleNamespace(delta=SimpleNamespace(content=None), finish_reason=answer["finish_reason"])
        return iter(
            [
                SimpleNamespace(choices=[text], usage=None, model="gpt-4o-mini"),
                SimpleNamespace(choices=[end], usage=usage, model="gpt-4o-mini"),
            ]
        )

    monkeypatch.setattr(llm_wrapper.litellm, "acompletion", fake_acompletion)
    monkeypatch.setattr(llm_wrapper.litellm, "completion", fake_completion)
    return SimpleNamespace(calls=calls, answer=answer)


def _generate(transcription="Una reunión", options=None) -> dict:
    return asyncio.run(llm_service.generate_estimation(transcription, options))


def _stream(messages=QUESTION, options=None) -> tuple[list[str], dict]:
    stream = stream_estimation(messages, options)
    return list(stream), stream.result


def test_the_second_identical_request_does_not_call_the_model(redis, model_calls):
    first, second = _generate(), _generate()

    assert len(model_calls.calls) == 1
    assert (first["cache_hit"], second["cache_hit"]) == (False, True)
    assert second["estimation"] == first["estimation"]
    assert (second["model"], second["finish_reason"]) == ("gpt-4o-mini", "stop")


def test_a_cached_answer_has_no_tokens_and_costs_nothing(redis, model_calls):
    first, second = _generate(), _generate()

    assert (second["input_tokens"], second["output_tokens"], second["cost_usd"]) == (0, 0, 0.0)
    assert budget.spent_today() == first["cost_usd"]


def test_a_different_transcription_calls_the_model_again(redis, model_calls):
    _generate("Una reunión")
    other = _generate("Otra reunión")

    assert len(model_calls.calls) == 2
    assert other["cache_hit"] is False


def test_a_change_of_options_calls_the_model_again(redis, model_calls):
    _generate()
    other = _generate(options=GenerationOptions(num_examples=1))

    assert len(model_calls.calls) == 2
    assert other["cache_hit"] is False


def test_a_truncated_answer_is_not_cached(redis, model_calls):
    model_calls.answer["finish_reason"] = "length"

    _generate()
    again = _generate()

    assert len(model_calls.calls) == 2
    assert again["cache_hit"] is False


def test_a_cached_stream_arrives_in_one_piece(redis, model_calls):
    _, first = _stream()
    deltas, second = _stream()

    assert len(model_calls.calls) == 1
    assert deltas == [BASIC]
    assert (first["cache_hit"], second["cache_hit"]) == (False, True)
    assert second["first_token_ms"] is not None


def test_the_endpoint_and_the_stream_share_the_cache(redis, model_calls):
    _generate()
    _, streamed = _stream()

    assert len(model_calls.calls) == 1
    assert streamed["cache_hit"] is True


def test_a_follow_up_is_cached_with_its_conversation(redis, model_calls):
    _stream(FOLLOW_UP)
    other_conversation = [QUESTION[0], {"role": "assistant", "content": "Otra"}, FOLLOW_UP[-1]]
    _, other = _stream(other_conversation)
    _, same = _stream(FOLLOW_UP)

    assert len(model_calls.calls) == 2
    assert (other["cache_hit"], same["cache_hit"]) == (False, True)


def test_two_phase_caches_the_extraction_and_the_estimation(redis, model_calls):
    options = GenerationOptions(preprocessing="two_phase")

    _generate(options=options)
    second = _generate(options=options)

    assert len(model_calls.calls) == 2
    assert (second["cache_hit"], second["cost_usd"]) == (True, 0.0)


def test_without_redis_every_request_calls_the_model(model_calls):
    _generate()
    second = _generate()

    assert len(model_calls.calls) == 2
    assert second["cache_hit"] is False


def test_the_endpoint_reports_the_cache_hit(client, redis, model_calls):
    client.post("/api/v1/estimate", json={"transcription": "Una reunión"})
    response = client.post("/api/v1/estimate", json={"transcription": "Una reunión"})

    assert response.json()["cache_hit"] is True
    assert len(model_calls.calls) == 1
