"""What a real model does with the prompt. Skipped unless RUN_LLM_EVAL=1: it
needs the API key of `.env` and spends tokens."""

import re

import pytest

from tests.conftest import BODY, RUN_LLM_EVAL

pytestmark = pytest.mark.skipif(not RUN_LLM_EVAL, reason="set RUN_LLM_EVAL=1 to call the LLM")

LAYOUT = {
    "phases_table": lambda text: "|---" in text and not re.search(r"^\d+\. ", text, re.MULTILINE),
    "line_items": lambda text: re.search(r"^1\. ", text, re.MULTILINE) and "|---" not in text,
    "narrative": lambda text: "|" not in text and not re.search(r"^(\d+\.|[-*]) ", text, re.MULTILINE),
}


@pytest.mark.parametrize("output_format", LAYOUT)
def test_the_model_answers_in_the_requested_layout(client, output_format):
    response = client.post(
        "/api/v1/estimate",
        json={**BODY, "detail_level": "summary", "output_format": output_format},
    )

    body = response.json()
    assert response.status_code == 200, body
    assert LAYOUT[output_format](body["text"]), body["text"]
    assert body["prompt_version"] == "v1" and body["finish_reason"] == "stop"
    assert body["input_tokens"] > 0 and body["output_tokens"] > 0
    assert "EUR" in body["text"]
