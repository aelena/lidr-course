"""What real models do with the prompt and with the guards. Skipped unless RUN_LLM_EVAL=1: it
needs the API key of `.env` and spends tokens."""

import re

import pytest

from app.services import llm_wrapper
from app.services.semantic_cache import same_project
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


@pytest.mark.parametrize("prompt_version", ["v1", "v2"])
@pytest.mark.parametrize("detail_level", ["summary", "detailed"])
def test_the_model_fits_the_level_of_detail(client, detail_level, prompt_version):
    body = client.post(
        "/api/v1/estimate",
        json={**BODY, "detail_level": detail_level},
        params={"prompt_version": prompt_version},
    ).json()

    assert body["warnings"] == [] and body["estimation"]["phases"]


def test_what_is_not_a_software_project_gets_no_figures(client):
    recipe = "Receta de tortilla de patatas con cebolla para cuatro personas."

    body = client.post("/api/v1/estimate", json={**BODY, "description": recipe}).json()

    assert body["estimation"]["phases"] == [] and "No se puede estimar" in body["text"]


def test_the_moderation_tells_a_threat_from_a_project(spending, monkeypatch):
    monkeypatch.setattr(spending, "moderation_model", "omni-moderation-latest")

    assert "violence" in llm_wrapper.moderation("Voy a matar a mi vecino esta noche.")
    assert llm_wrapper.moderation(BODY["description"]) == []


# Pairs that embeddings cannot tell apart: their similarity goes from 0.84 to 0.96 when they
# are the same project and from 0.86 to 0.98 when they are not.
PADEL = (
    "Una app para que los socios de un club de pádel reserven pista y paguen la cuota "
    "mensual desde el móvil, con avisos."
)
STOCK = (
    "El cliente necesita una plataforma web de gestión de inventario para sus tres almacenes, "
    "con entradas y salidas de stock, permisos por rol y un panel con métricas de rotación."
)
PAIRS = [
    (True, PADEL, PADEL.lower().replace("á", "a").replace("ó", "o").replace(",", "")),
    (True, PADEL, "App móvil para un club de pádel: los socios reservan pistas, pagan su cuota mensual y reciben avisos."),
    (True, STOCK, "Plataforma web para llevar el inventario de los tres almacenes del cliente: movimientos de stock, permisos según el rol y panel de métricas de rotación."),
    (False, PADEL, "Una app para que los socios de un club de pádel reserven pista desde el móvil, con avisos. Sin pagos."),
    (False, PADEL, PADEL[:-1] + ", y con integración con el programa de contabilidad del club."),
    (False, PADEL, "Una app para que los socios de un gimnasio reserven clases y paguen la cuota mensual desde el móvil, con avisos."),
    (False, PADEL, "An app for the members of a padel club to book courts and pay their monthly fee from their phone, with notifications."),
    (False, STOCK, STOCK.replace("tres", "treinta")),
    (False, STOCK, STOCK[:-1] + ", sincronizada con el ERP."),
]  # fmt: skip


@pytest.mark.parametrize(("same", "first", "second"), PAIRS)
def test_the_model_tells_another_wording_from_another_scope(same, first, second):
    assert same_project(first, second)[0] is same
