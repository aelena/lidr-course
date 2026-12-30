"""Lo que cuesta una llamada al modelo, a partir de los tokens que informa el proveedor.

La tabla de precios se mantiene a mano: los proveedores cambian sus precios, y un
modelo que no está en ella no tiene coste conocido.

`price_for` es pura; `call_cost` también lo sería si no avisara en el log de los
modelos sin precio.
"""

import re
from typing import NamedTuple

import structlog

log = structlog.get_logger()


class Price(NamedTuple):
    """USD por millón de tokens, de entrada y de salida."""

    input: float
    output: float


PRICES: dict[str, Price] = {
    "gpt-4o-mini": Price(0.15, 0.60),
    "gpt-4o": Price(2.50, 10.00),
    "claude-haiku-4-5": Price(1.00, 5.00),
    "text-embedding-3-small": Price(0.02, 0.00),
}

# La fecha que un proveedor añade a la versión de un modelo: -2024-07-18 o -20251001.
_SNAPSHOT_DATE = re.compile(r"-(\d{4}-\d{2}-\d{2}|\d{8})$")


def price_for(model: str) -> Price | None:
    """El precio de un modelo, lleve o no la fecha de su versión; `None` si no está."""
    return PRICES.get(model) or PRICES.get(_SNAPSHOT_DATE.sub("", model))


def call_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """El coste en USD de esos tokens; `None` si el modelo no está en la tabla de precios."""
    price = price_for(model)
    if price is None:
        log.warning("model_price_unknown", model=model)
        return None
    cost = (input_tokens * price.input + output_tokens * price.output) / 1_000_000
    return round(cost, 8)
