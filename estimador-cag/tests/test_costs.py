"""El coste de una llamada, a partir de sus tokens y de la tabla de precios."""

import pytest

from app.services.costs import PRICES, call_cost, price_for


def test_the_cost_adds_input_and_output_tokens_at_their_own_price():
    # gpt-4o-mini: 0,15 USD por millón de tokens de entrada y 0,60 por millón de salida.
    assert call_cost("gpt-4o-mini", 1_000_000, 0) == 0.15
    assert call_cost("gpt-4o-mini", 0, 1_000_000) == 0.60
    assert call_cost("gpt-4o-mini", 800, 90) == 0.000174


@pytest.mark.parametrize(
    ("model", "cost"),
    [
        ("gpt-4o-mini", 0.75),
        ("gpt-4o", 12.50),
        ("claude-haiku-4-5", 6.00),
    ],
)
def test_each_model_of_the_table_has_its_price(model, cost):
    assert call_cost(model, 1_000_000, 1_000_000) == cost


def test_a_call_without_tokens_costs_nothing():
    assert call_cost("gpt-4o", 0, 0) == 0


@pytest.mark.parametrize(
    ("model", "base"),
    [
        ("gpt-4o-mini-2024-07-18", "gpt-4o-mini"),
        ("gpt-4o-2024-08-06", "gpt-4o"),
        ("claude-haiku-4-5-20251001", "claude-haiku-4-5"),
    ],
)
def test_a_dated_model_name_is_priced_as_its_base_model(model, base):
    assert price_for(model) == PRICES[base]


def test_gpt_4o_mini_is_not_priced_as_gpt_4o():
    assert price_for("gpt-4o-mini-2024-07-18") != PRICES["gpt-4o"]
    assert call_cost("gpt-4o-mini-2024-07-18", 1_000_000, 0) == 0.15


@pytest.mark.parametrize("model", ["otro", "gpt-4o-audio-preview", "gpt-4", "claude-haiku-4"])
def test_a_model_that_is_not_in_the_table_has_no_cost(model):
    assert price_for(model) is None
    assert call_cost(model, 800, 90) is None
