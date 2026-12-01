"""Daily spend of the service and the two thresholds that watch it.

The budget is checked before calling the model, against what is already
spent: the call that crosses the limit completes and the next one is stopped.
Days are UTC. The spend lives behind `SpendStore`, so a shared store (Redis)
can replace the in-memory one without touching the callers.
"""

from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from threading import Lock
from typing import Any, Protocol

import structlog

from app.config import get_settings

log = structlog.get_logger()


class SpendStore(Protocol):
    """Accumulated spend in USD, per day."""

    def add(self, day: date, amount_usd: float) -> float:
        """Add to the spend of a day and return its new total."""
        ...

    def spent(self, day: date) -> float: ...


class InMemorySpendStore:
    """Spend of this process only; it starts from zero on every restart."""

    def __init__(self) -> None:
        # The streaming endpoint runs in a threadpool, so calls arrive from several threads.
        self._lock = Lock()
        self._spent: dict[date, float] = {}

    def add(self, day: date, amount_usd: float) -> float:
        with self._lock:
            # Only the given day is kept: earlier days are never read again.
            self._spent = {day: self._spent.get(day, 0.0) + amount_usd}
            return self._spent[day]

    def spent(self, day: date) -> float:
        with self._lock:
            return self._spent.get(day, 0.0)


@lru_cache
def get_spend_store() -> SpendStore:
    """The store of the process; `get_spend_store.cache_clear()` starts a new one."""
    return InMemorySpendStore()


class BudgetExceededError(Exception):
    """The day's spend has reached the daily budget and the service is set to block."""

    def __init__(self, spent_usd: float, limit_usd: float) -> None:
        super().__init__(
            f"Spent {spent_usd:.4f} USD today (UTC) of a daily budget of {limit_usd:.4f} USD."
        )
        self.spent_usd, self.limit_usd = spent_usd, limit_usd


def today() -> date:
    return datetime.now(UTC).date()


def seconds_until_reset(now: datetime | None = None) -> int:
    """Seconds left until the next UTC midnight, when the spend starts from zero."""
    now = now or datetime.now(UTC)
    midnight = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), UTC)
    return max(1, round((midnight - now).total_seconds()))


def spent_today() -> float:
    return round(get_spend_store().spent(today()), 8)


def check_budget() -> None:
    """Call before the model: stop, or warn, when the daily budget is already spent."""
    settings = get_settings()
    limit, spent = settings.daily_budget_usd, spent_today()
    if limit is None or spent < limit:
        return
    log.warning(
        "daily_budget_exceeded",
        spent_usd=spent,
        budget_usd=limit,
        action=settings.budget_action,
    )
    if settings.budget_action == "block":
        raise BudgetExceededError(spent, limit)


def record_spend(cost_usd: float | None, **context: Any) -> None:
    """Add the cost of a request to the day; a request of unknown cost does not count."""
    if cost_usd is None:
        return
    spent = get_spend_store().add(today(), cost_usd)
    alert = get_settings().cost_alert_usd
    if alert is not None and cost_usd > alert:
        log.warning("expensive_response", cost_usd=cost_usd, alert_usd=alert, **context)
    log.debug("spend_recorded", cost_usd=cost_usd, spent_today_usd=round(spent, 8))


def usage() -> dict[str, Any]:
    """The day's spend against the configured budget."""
    settings = get_settings()
    limit, spent = settings.daily_budget_usd, spent_today()
    return {
        "day": today(),
        "spent_usd": spent,
        "budget_usd": limit,
        "budget_action": settings.budget_action,
        "remaining_usd": None if limit is None else round(max(0.0, limit - spent), 8),
    }
