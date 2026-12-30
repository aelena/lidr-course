"""El gasto diario del servicio y los dos umbrales que lo vigilan.

El presupuesto se comprueba antes de llamar al modelo, contra lo ya gastado: la
llamada que cruza el límite termina y la siguiente se detiene. Los días son UTC.
El gasto vive detrás de `SpendStore`: en Redis cuando `REDIS_URL` está definida,
para que todos los procesos compartan una cuenta que sobrevive a los reinicios, y
en la memoria del proceso en caso contrario.

Casi todo es borde impuro (reloj, almacén, configuración y log). La excepción es
`seconds_until_reset`, que es pura si se le pasa la hora.
"""

from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from threading import Lock
from typing import Any, Protocol

import redis
import structlog

from app.config import get_settings
from app.services.redis_client import get_redis

log = structlog.get_logger()


class SpendStore(Protocol):
    """El gasto acumulado en USD, por días."""

    def add(self, day: date, amount_usd: float) -> float:
        """Sumar al gasto de un día y devolver su nuevo total."""
        ...

    def spent(self, day: date) -> float: ...


class InMemorySpendStore:
    """El gasto de este proceso y de ninguno más; empieza de cero en cada reinicio."""

    def __init__(self) -> None:
        # El endpoint de streaming corre en un threadpool: las llamadas llegan desde varios hilos.
        self._lock = Lock()
        self._spent: dict[date, float] = {}

    def add(self, day: date, amount_usd: float) -> float:
        with self._lock:
            # Solo se guarda el día indicado: los anteriores no se vuelven a leer.
            self._spent = {day: self._spent.get(day, 0.0) + amount_usd}
            return self._spent[day]

    def spent(self, day: date) -> float:
        with self._lock:
            return self._spent.get(day, 0.0)


class RedisSpendStore:
    """El gasto que comparten todos los procesos del servicio y que se conserva al reiniciar.

    Mientras no se puede llegar a Redis el gasto se cuenta en memoria, así que un
    Redis caído relaja el presupuesto en vez de hacer fallar las peticiones.
    """

    KEY_PREFIX = "spend:"
    # La clave de un día le sobrevive uno más y después Redis la descarta.
    TTL_SECONDS = 2 * 86_400

    def __init__(self, client: redis.Redis) -> None:
        self._client, self._offline = client, InMemorySpendStore()

    def add(self, day: date, amount_usd: float) -> float:
        key = self.KEY_PREFIX + day.isoformat()
        try:
            total, _ = (
                self._client.pipeline()
                .incrbyfloat(key, amount_usd)
                .expire(key, self.TTL_SECONDS)
                .execute()
            )
        except redis.RedisError as error:
            log.warning("spend_store_unavailable", operation="add", error=str(error))
            return self._offline.add(day, amount_usd)
        return float(total)

    def spent(self, day: date) -> float:
        try:
            return float(self._client.get(self.KEY_PREFIX + day.isoformat()) or 0.0)
        except redis.RedisError as error:
            log.warning("spend_store_unavailable", operation="spent", error=str(error))
            return self._offline.spent(day)


@lru_cache
def get_spend_store() -> SpendStore:
    """El almacén del proceso, único; con `get_spend_store.cache_clear()` se crea otro."""
    return RedisSpendStore(client) if (client := get_redis()) else InMemorySpendStore()


class BudgetExceededError(Exception):
    """El gasto del día ha alcanzado el presupuesto y el servicio está configurado para bloquear."""

    def __init__(self, spent_usd: float, limit_usd: float) -> None:
        super().__init__(
            f"Spent {spent_usd:.4f} USD today (UTC) of a daily budget of {limit_usd:.4f} USD."
        )
        self.spent_usd, self.limit_usd = spent_usd, limit_usd


def today() -> date:
    return datetime.now(UTC).date()


def seconds_until_reset(now: datetime | None = None) -> int:
    """Los segundos que faltan para la próxima medianoche UTC, cuando el gasto empieza de cero.

    Nunca es menos de 1. Sin `now` se usa la hora actual.
    """
    now = now or datetime.now(UTC)
    midnight = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), UTC)
    return max(1, round((midnight - now).total_seconds()))


def spent_today() -> float:
    return round(get_spend_store().spent(today()), 8)


def check_budget() -> None:
    """Se llama antes que al modelo: detiene o avisa si el presupuesto del día ya está gastado.

    Con `BUDGET_ACTION=block` lanza `BudgetExceededError`; con `warn` solo lo deja en el log.
    """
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
    """Sumar al día el coste de una petición; si es desconocido (`None`), no cuenta.

    Avisa en el log cuando supera `COST_ALERT_USD`; `context` son los datos que acompañan al aviso.
    """
    if cost_usd is None:
        return
    spent = get_spend_store().add(today(), cost_usd)
    alert = get_settings().cost_alert_usd
    if alert is not None and cost_usd > alert:
        log.warning("expensive_response", cost_usd=cost_usd, alert_usd=alert, **context)
    log.debug("spend_recorded", cost_usd=cost_usd, spent_today_usd=round(spent, 8))


def usage() -> dict[str, Any]:
    """El gasto del día frente al presupuesto configurado, como lo enseña la API."""
    settings = get_settings()
    limit, spent = settings.daily_budget_usd, spent_today()
    return {
        "day": today(),
        "spent_usd": spent,
        "budget_usd": limit,
        "budget_action": settings.budget_action,
        "remaining_usd": None if limit is None else round(max(0.0, limit - spent), 8),
    }
