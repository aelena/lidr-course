"""La cache por significado: parecido no es igual, y solo se sirve lo que es igual."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from redis import ConnectionError as RedisConnectionError

from app.services import budget, llm_wrapper, semantic_cache
from app.services.llm_service import generate_estimation
from app.services.llm_wrapper import Completion, LLMServiceError
from tests.conftest import ANSWER, BODY

ORIGINAL = BODY["description"]
REWORDED = "App para un club de pádel: los socios reservan pista y pagan desde ella."
FAR = "Una intranet para gestionar las vacaciones de la plantilla de una fábrica."
VECTORS = {ORIGINAL: [1.0, 0.0], REWORDED: [0.9, 0.1], FAR: [0.0, 1.0]}
EMBEDDING_COST, VERDICT_COST = 0.000001, 0.0000435
SAME = {"differences": [], "first_language": "es", "second_language": "es"}


@pytest.fixture
def meaning(spending, monkeypatch, redis, model):
    """Activar la cache, con embeddings de VECTORS y un modelo que responde `verdict`."""
    state = SimpleNamespace(embedded=[], compared=[], verdict=SAME, fail=None)

    def fake_embed(text):
        state.embedded.append(text)
        return VECTORS[text], EMBEDDING_COST

    def fake_complete(model, system, messages, **options):
        state.compared.append(messages[0]["content"])
        if state.fail:
            raise state.fail
        text = state.verdict if isinstance(state.verdict, str) else json.dumps(state.verdict)
        return Completion(text, "stop", 250, 10)

    monkeypatch.setattr(spending, "semantic_cache", "on")
    monkeypatch.setattr(llm_wrapper, "embed", fake_embed)
    monkeypatch.setattr(llm_wrapper, "complete", fake_complete)
    return state


@pytest.fixture
def ask(make_request):
    return lambda description=ORIGINAL, version="v1", **fields: generate_estimation(
        make_request(description=description, **fields), version
    )


# --- un acierto ----------------------------------------------------------------------


def test_another_wording_of_the_same_project_is_not_estimated_again(meaning, model, ask):
    first, second = ask(), ask(REWORDED)

    assert len(model.calls) == 1
    assert (first["cache"], second["cache"]) == (None, "semantic")
    assert second["cache_hit"] is True and second["text"] == first["text"] == ANSWER
    assert 0.98 < second["similarity"] < 1


def test_a_hit_costs_what_it_took_to_recognise_it(meaning, ask):
    first, second = ask(), ask(REWORDED)

    assert first["cost_usd"] == pytest.approx(0.000174 + EMBEDDING_COST)
    assert second["cost_usd"] == pytest.approx(EMBEDDING_COST + VERDICT_COST)
    assert second["input_tokens"] == second["attempts"] == 0
    assert budget.spent_today() == pytest.approx(first["cost_usd"] + second["cost_usd"])


def test_the_exact_match_comes_first_and_stays_free(meaning, ask):
    ask()
    again = ask()

    assert (again["cache"], again["cost_usd"], again["similarity"]) == ("exact", 0.0, None)
    assert meaning.embedded == [ORIGINAL]


def test_a_wording_once_recognised_is_an_exact_match_afterwards(meaning, ask):
    assert [ask()["cache"], ask(REWORDED)["cache"], ask(REWORDED)["cache"]] == [None, "semantic", "exact"]
    assert len(meaning.compared) == 1


# --- parecido no es igual --------------------------------------------------------------


@pytest.mark.parametrize(
    "verdict",
    [
        {**SAME, "differences": ["Only one has payments"]},
        {**SAME, "second_language": "en"},
        "no es JSON",
    ],
    ids=["another scope", "another language", "unreadable"],
)
def test_a_near_description_that_is_not_the_same_project_is_estimated(meaning, model, ask, verdict):
    meaning.verdict = verdict
    ask()

    assert ask(REWORDED)["cache"] is None
    assert len(model.calls) == 2
    assert ORIGINAL in meaning.compared[0] and REWORDED in meaning.compared[0]


def test_a_far_description_is_not_even_compared(meaning, model, ask):
    ask()
    ask(FAR)

    assert len(model.calls) == 2 and meaning.compared == []


def test_the_nearest_of_several_is_the_one_compared(meaning, ask):
    ask(FAR)
    ask()
    ask(REWORDED)

    (comparison,) = meaning.compared
    assert ORIGINAL in comparison and FAR not in comparison


@pytest.mark.parametrize(
    "other",
    [
        {"project_type": "web_saas"},
        {"detail_level": "detailed"},
        {"output_format": "narrative"},
        {"version": "v2"},
        {"reference_projects": [{"name": "Portal", "hours": 10, "cost_eur": 550}]},
    ],
    ids=lambda other: next(iter(other)),
)
def test_descriptions_are_only_compared_within_the_same_question(meaning, model, ask, other):
    ask()

    assert ask(REWORDED, **other)["cache"] is None
    assert len(model.calls) == 2 and meaning.compared == []


# --- cómo funciona ----------------------------------------------------------------------


def test_observing_compares_but_serves_nothing(meaning, model, ask, spending, monkeypatch):
    monkeypatch.setattr(spending, "semantic_cache", "observe")
    ask()

    assert ask(REWORDED)["cache"] is None
    assert len(model.calls) == 2 and len(meaning.compared) == 1


def test_switched_off_it_computes_no_embedding(meaning, ask, spending, monkeypatch):
    monkeypatch.setattr(spending, "semantic_cache", "off")
    ask()
    ask(REWORDED)

    assert meaning.embedded == []


def test_without_redis_it_computes_no_embedding(meaning, ask, monkeypatch):
    monkeypatch.setattr(semantic_cache, "get_redis", lambda: None)

    assert ask()["text"] == ANSWER and meaning.embedded == []


def test_without_an_embedding_the_model_answers(meaning, ask, monkeypatch):
    monkeypatch.setattr(llm_wrapper, "embed", lambda text: None)

    assert ask()["text"] == ask(REWORDED)["text"] == ANSWER


def test_a_comparison_that_fails_is_a_miss(meaning, model, ask):
    meaning.fail = LLMServiceError("503")
    ask()

    assert ask(REWORDED)["cache"] is None and len(model.calls) == 2


def test_a_redis_that_is_down_is_a_miss_not_an_error(meaning, ask, monkeypatch):
    def down(*args, **kwargs):
        raise RedisConnectionError("connection refused")

    monkeypatch.setattr(
        semantic_cache, "get_redis", lambda: SimpleNamespace(zrangebyscore=down, pipeline=down)
    )

    assert ask()["text"] == ANSWER


# --- el almacén --------------------------------------------------------------------------


def _store(n: int, bucket: str = "b") -> None:
    semantic_cache.store(bucket, f"Proyecto {n}", np.array([1.0, n / 1000]), {"n": n})


def test_an_entry_expires_on_its_own_even_if_its_bucket_is_alive(redis, monkeypatch, spending):
    monkeypatch.setattr(spending, "cache_ttl_seconds", 100)
    now = [1000.0]
    monkeypatch.setattr(semantic_cache.time, "time", lambda: now[0])
    _store(1)
    now[0] = 1090.0
    _store(2)
    now[0] = 1150.0

    assert semantic_cache.nearest("b", np.array([1.0, 0.001], np.float32)).answer == {"n": 2}


def test_a_bucket_keeps_only_the_latest(redis, monkeypatch):
    monkeypatch.setattr(semantic_cache, "MAX_PER_BUCKET", 3)
    for n in range(5):
        _store(n)

    kept = [json.loads(entry)["answer"]["n"] for entry in redis.zrange("semantic:b", 0, -1)]
    assert sorted(kept) == [2, 3, 4]
    assert redis.ttl("semantic:b") > 0


# --- las llamadas del wrapper en las que se apoya ------------------------------------------


def test_an_embedding_comes_with_its_cost(monkeypatch):
    def fake_embedding(**request):
        assert (request["model"], request["input"]) == ("openai/text-embedding-3-small", ["Hola"])
        usage = SimpleNamespace(prompt_tokens=50)
        return SimpleNamespace(data=[{"embedding": [0.1, 0.2]}], usage=usage)

    monkeypatch.setattr(llm_wrapper.litellm, "embedding", fake_embedding)

    assert llm_wrapper.embed("Hola") == ([0.1, 0.2], 0.000001)


def test_an_embedding_that_fails_is_none(monkeypatch, spending):
    def failing(**request):
        raise RuntimeError("503")

    monkeypatch.setattr(llm_wrapper.litellm, "embedding", failing)
    assert llm_wrapper.embed("Hola") is None

    monkeypatch.setattr(spending, "openai_api_key", None)
    assert llm_wrapper.embed("Hola") is None
