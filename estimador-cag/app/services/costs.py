"""What a call to the model costs, from the token counts the provider reports.

The price table is maintained by hand: providers change their prices, and a
model that is not listed has no known cost.
"""

import re
from typing import NamedTuple

import structlog

log = structlog.get_logger()


class Price(NamedTuple):
    """USD per million tokens."""

    input: float
    output: float


PRICES: dict[str, Price] = {
    "gpt-4o-mini": Price(0.15, 0.60),
    "gpt-4o": Price(2.50, 10.00),
    "claude-haiku-4-5": Price(1.00, 5.00),
    "text-embedding-3-small": Price(0.02, 0.00),
}

# The date a provider appends to a model snapshot: -2024-07-18 or -20251001.
_SNAPSHOT_DATE = re.compile(r"-(\d{4}-\d{2}-\d{2}|\d{8})$")


def price_for(model: str) -> Price | None:
    """The price of a model, whether it is named with its snapshot date or without."""
    return PRICES.get(model) or PRICES.get(_SNAPSHOT_DATE.sub("", model))


def call_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Cost in USD of the given tokens; None when the model is not in the price table."""
    price = price_for(model)
    if price is None:
        log.warning("model_price_unknown", model=model)
        return None
    cost = (input_tokens * price.input + output_tokens * price.output) / 1_000_000
    return round(cost, 8)
