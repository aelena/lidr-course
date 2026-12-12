"""The daily spend and its two thresholds; the provider is a double, no LLM is called."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from types import SimpleNamespace

import pytest
from redis import ConnectionError as RedisConnectionError

from app.context.examples import ESTIMATION_EXAMPLES
from app.services import budget, costs, llm_service
from app.services.budget import BudgetExceededError, InMemorySpendStore, RedisSpendStore
from app.services.llm_service import Completion, GenerationOptions

BASIC = ESTIMATION_EXAMPLES[0]["estimation"]
QUESTION = [{"role": "user", "content": "Una reunión"}]
# What the stubbed provider reports per call: 800 input and 90 output tokens of gpt-4o-mini.
CALL_COST = 0.000174


class Recorder:
    """Stands in for a structlog logger and keeps the warnings."""

    def __init__(self) -> None:
        self.warnings: list[tuple[str, dict]] = []

    def warning(self, event: str, **fields) -> None:
        self.warnings.append((event, fields))

    def debug(self, event: str, **fields) -> None:
        pass


@pytest.fixture
def warnings(monkeypatch) -> list[tuple[str, dict]]:
    recorder = Recorder()
    monkeypatch.setattr(budget, "log", recorder)
    monkeypatch.setattr(costs, "log", recorder)
    return recorder.warnings


@pytest.fixture
def provider_calls(monkeypatch) -> list[str]:
    """Answer every provider call, complete or streamed, and record its model."""
    calls = []

    async def fake_complete(model, system, messages, *, max_tokens, reasoning_effort=None):
        calls.append(model)
        return Completion(BASIC, "stop", 800, 90)

    def fake_stream(model, system, messages, *, max_tokens, reasoning_effort=None):
        calls.append(model)
        yield BASIC
        return Completion(BASIC, "stop", 800, 90)

    monkeypatch.setattr(llm_service.llm_wrapper, "complete", fake_complete)
    monkeypatch.setattr(llm_service.llm_wrapper, "stream", fake_stream)
    return calls


def _generate(options: GenerationOptions | None = None) -> dict:
    return asyncio.run(llm_service.generate_estimation("Una reunión", options))


def _stream(options: GenerationOptions | None = None) -> dict:
    stream = llm_service.stream_estimation(QUESTION, options)
    list(stream)
    return stream.result


# --- the store ---------------------------------------------------------------


def test_the_store_adds_up_the_spend_of_a_day():
    store, day = InMemorySpendStore(), date(2026, 12, 1)

    assert store.spent(day) == 0
    assert store.add(day, 0.25) == 0.25
    assert store.add(day, 0.50) == 0.75
    assert store.spent(day) == 0.75


def test_a_new_day_starts_from_zero():
    store = InMemorySpendStore()
    store.add(date(2026, 12, 1), 0.25)

    assert store.spent(date(2026, 12, 2)) == 0
    assert store.add(date(2026, 12, 2), 0.10) == 0.10


def test_the_store_loses_nothing_when_several_threads_add_at_once():
    store, day = InMemorySpendStore(), date(2026, 12, 1)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: store.add(day, 1.0), range(2000)))

    assert store.spent(day) == 2000


def test_the_store_of_the_process_is_one_until_it_is_reset():
    store = budget.get_spend_store()
    store.add(budget.today(), 0.25)

    assert budget.get_spend_store() is store
    budget.get_spend_store.cache_clear()
    assert budget.spent_today() == 0


def test_without_redis_the_spend_lives_in_memory():
    assert isinstance(budget.get_spend_store(), InMemorySpendStore)


def test_with_redis_the_spend_lives_in_redis(redis):
    budget.record_spend(0.25)

    assert isinstance(budget.get_spend_store(), RedisSpendStore)
    assert float(redis.get(f"spend:{budget.today().isoformat()}")) == 0.25


def test_the_redis_store_adds_up_the_spend_of_a_day(redis):
    store, day = RedisSpendStore(redis), date(2026, 12, 1)

    assert store.spent(day) == 0
    assert store.add(day, 0.25) == 0.25
    assert store.add(day, 0.50) == 0.75
    assert store.spent(date(2026, 12, 2)) == 0


def test_two_processes_share_the_spend_and_a_restart_keeps_it(redis):
    day = date(2026, 12, 1)
    RedisSpendStore(redis).add(day, 0.25)

    assert RedisSpendStore(redis).add(day, 0.50) == 0.75
    assert RedisSpendStore(redis).spent(day) == 0.75


def test_the_spend_of_a_day_expires_from_redis(redis):
    RedisSpendStore(redis).add(date(2026, 12, 1), 0.25)

    assert 0 < redis.ttl("spend:2026-12-01") <= RedisSpendStore.TTL_SECONDS


def test_with_redis_down_the_spend_is_counted_in_memory(warnings):
    def down(*args, **kwargs):
        raise RedisConnectionError("connection refused")

    store, day = RedisSpendStore(SimpleNamespace(pipeline=down, get=down)), date(2026, 12, 1)

    assert store.add(day, 0.25) == 0.25
    assert store.add(day, 0.50) == 0.75
    assert store.spent(day) == 0.75
    assert {event for event, _ in warnings} == {"spend_store_unavailable"}


def test_the_day_ends_at_utc_midnight():
    assert budget.seconds_until_reset(datetime(2026, 12, 1, 23, 59, 30, tzinfo=UTC)) == 30
    assert budget.seconds_until_reset(datetime(2026, 12, 1, 0, 0, 0, tzinfo=UTC)) == 86400


# --- the daily budget --------------------------------------------------------


def test_without_a_budget_nothing_is_checked():
    budget.record_spend(1000.0)

    budget.check_budget()


def test_below_the_budget_the_call_goes_on(spending, monkeypatch, warnings):
    monkeypatch.setattr(spending, "daily_budget_usd", 1.0)
    budget.record_spend(0.99)

    budget.check_budget()

    assert warnings == []


def test_once_the_budget_is_reached_the_call_is_blocked(spending, monkeypatch, warnings):
    monkeypatch.setattr(spending, "daily_budget_usd", 1.0)
    budget.record_spend(1.0)

    with pytest.raises(BudgetExceededError) as raised:
        budget.check_budget()

    assert (raised.value.spent_usd, raised.value.limit_usd) == (1.0, 1.0)
    assert str(raised.value) == "Spent 1.0000 USD today (UTC) of a daily budget of 1.0000 USD."
    assert warnings == [
        ("daily_budget_exceeded", {"spent_usd": 1.0, "budget_usd": 1.0, "action": "block"})
    ]


def test_with_the_warn_action_a_spent_budget_only_logs(spending, monkeypatch, warnings):
    monkeypatch.setattr(spending, "daily_budget_usd", 1.0)
    monkeypatch.setattr(spending, "budget_action", "warn")
    budget.record_spend(1.5)

    budget.check_budget()

    assert warnings == [
        ("daily_budget_exceeded", {"spent_usd": 1.5, "budget_usd": 1.0, "action": "warn"})
    ]


def test_yesterdays_spend_does_not_count_today(spending, monkeypatch):
    monkeypatch.setattr(spending, "daily_budget_usd", 1.0)
    budget.record_spend(5.0)
    monkeypatch.setattr(budget, "today", lambda: date(2999, 1, 1))

    budget.check_budget()

    assert budget.spent_today() == 0


# --- the alert for one expensive response ------------------------------------


def test_a_response_above_the_alert_logs_a_warning_and_still_counts(
    spending, monkeypatch, warnings
):
    monkeypatch.setattr(spending, "cost_alert_usd", 0.05)

    budget.record_spend(0.06, model="gpt-4o")

    assert warnings == [
        ("expensive_response", {"cost_usd": 0.06, "alert_usd": 0.05, "model": "gpt-4o"})
    ]
    assert budget.spent_today() == 0.06


@pytest.mark.parametrize("alert", [None, 0.06, 1.0])
def test_a_response_at_or_below_the_alert_logs_nothing(spending, monkeypatch, warnings, alert):
    monkeypatch.setattr(spending, "cost_alert_usd", alert)

    budget.record_spend(0.06)

    assert warnings == []


def test_a_response_of_unknown_cost_does_not_count():
    budget.record_spend(None)

    assert budget.spent_today() == 0


# --- usage -------------------------------------------------------------------


def test_usage_without_a_budget_has_nothing_remaining_to_report():
    budget.record_spend(0.25)

    assert budget.usage() == {
        "day": budget.today(),
        "spent_usd": 0.25,
        "budget_usd": None,
        "budget_action": "block",
        "remaining_usd": None,
    }


def test_usage_reports_what_is_left_and_never_less_than_zero(spending, monkeypatch):
    monkeypatch.setattr(spending, "daily_budget_usd", 1.0)
    monkeypatch.setattr(spending, "budget_action", "warn")

    budget.record_spend(0.25)
    assert budget.usage()["remaining_usd"] == 0.75
    assert budget.usage()["budget_action"] == "warn"

    budget.record_spend(2.0)
    assert budget.usage()["remaining_usd"] == 0


# --- the service -------------------------------------------------------------


def test_a_generated_estimation_carries_its_cost_and_adds_it_to_the_day(provider_calls):
    result = _generate()

    assert result["cost_usd"] == CALL_COST
    assert budget.spent_today() == CALL_COST


def test_a_streamed_estimation_carries_its_cost_and_adds_it_to_the_day(provider_calls):
    result = _stream()

    assert result["cost_usd"] == CALL_COST
    assert budget.spent_today() == CALL_COST


@pytest.mark.parametrize("run", [_generate, _stream])
def test_two_phase_costs_the_extraction_call_too(provider_calls, run):
    result = run(GenerationOptions(preprocessing="two_phase"))

    assert len(provider_calls) == 2
    assert result["cost_usd"] == 2 * CALL_COST
    assert budget.spent_today() == 2 * CALL_COST


@pytest.mark.parametrize("run", [_generate, _stream])
def test_a_model_without_a_price_costs_null_and_does_not_count(provider_calls, warnings, run):
    result = run(GenerationOptions(model="otro"))

    assert result["cost_usd"] is None
    assert budget.spent_today() == 0
    assert warnings == [("model_price_unknown", {"model": "otro"})]


@pytest.mark.parametrize("run", [_generate, _stream])
def test_the_call_that_crosses_the_budget_completes_and_the_next_one_is_blocked(
    spending, monkeypatch, provider_calls, run
):
    monkeypatch.setattr(spending, "daily_budget_usd", CALL_COST / 2)

    assert run()["cost_usd"] == CALL_COST
    with pytest.raises(BudgetExceededError):
        run()

    assert len(provider_calls) == 1  # the blocked request never reached the provider
    assert budget.spent_today() == CALL_COST


def test_a_blocked_stream_fails_when_it_is_iterated_not_when_it_is_created(
    spending, monkeypatch, provider_calls
):
    monkeypatch.setattr(spending, "daily_budget_usd", 0)

    stream = llm_service.stream_estimation(QUESTION)

    with pytest.raises(BudgetExceededError):
        next(iter(stream))
    assert provider_calls == []


@pytest.mark.parametrize("run", [_generate, _stream])
def test_with_the_warn_action_the_model_is_still_called(
    spending, monkeypatch, provider_calls, warnings, run
):
    monkeypatch.setattr(spending, "daily_budget_usd", CALL_COST / 2)
    monkeypatch.setattr(spending, "budget_action", "warn")

    run()
    run()

    assert len(provider_calls) == 2
    assert budget.spent_today() == 2 * CALL_COST
    assert [event for event, _ in warnings] == ["daily_budget_exceeded"]


def test_a_response_above_the_alert_is_returned_all_the_same(
    spending, monkeypatch, provider_calls, warnings
):
    monkeypatch.setattr(spending, "cost_alert_usd", CALL_COST / 2)

    result = _generate()

    assert result["estimation"] == BASIC
    assert warnings == [
        (
            "expensive_response",
            {"cost_usd": CALL_COST, "alert_usd": CALL_COST / 2, "model": "gpt-4o-mini"},
        )
    ]
