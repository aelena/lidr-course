"""Lo que solo dice un navegador: que la página funciona, del formulario a la respuesta."""

from playwright.sync_api import expect

from app.prompts.loader import render_estimation_prompt
from app.schemas.estimation import TurnRequest
from app.sessions import ConversationHistory, Session
from e2e.page import choose, main, message_box, say, sidebar, submit
from tests.conftest import BODY

HEADING = "Estimación: App de Reservas del Club de Pádel"


def prompt_of(version: str = "v1", **choices) -> dict[str, str]:
    """Lo que recibe el modelo con el primer mensaje de una conversación."""
    system, user = render_estimation_prompt(
        TurnRequest(**{**BODY, **choices}), version, Session(ConversationHistory(6))
    )
    return {"system": system, "user": user}


def test_the_page_is_a_form_with_the_fields_of_the_contract(form, shot):
    expect(form.get_by_role("heading", name="Estimador CAG")).to_be_visible()
    expect(message_box(form)).to_be_editable()
    expect(main(form).get_by_text("Documentos del proyecto")).to_be_visible()
    expect(form.get_by_role("combobox", name="Tipo de proyecto")).to_be_visible()
    for option in ("Resumen", "Medio", "Detallado", "Tabla de fases", "Lista de partidas", "Texto narrativo"):
        expect(main(form).get_by_text(option, exact=True)).to_be_visible()
    shot("01-formulario")


def test_a_submitted_form_shows_the_estimation_as_a_rendered_table(form, model, shot):
    choose(form, "Tipo de proyecto", "App móvil")
    say(form, BODY["description"], turn=1)

    expect(main(form).get_by_role("heading", name=HEADING)).to_be_visible()
    table = main(form).get_by_role("table")
    expect(table.get_by_role("row")).to_have_count(6)  # cabecera, cuatro fases y el total
    expect(table).to_contain_text("12.900")
    closing = main(form).get_by_role("listitem")
    expect(closing).to_have_count(8)  # equipo, duración, confianza, salvedad y qué cubre cada fase
    expect(closing.first).to_contain_text("Equipo recomendado:")
    assert model == [prompt_of()]
    shot("02-estimacion")


def test_the_sidebar_reports_the_call(form):
    say(form, BODY["description"], turn=1)

    panel = sidebar(form)
    expect(panel).to_contain_text("1.390")
    expect(panel).to_contain_text("163")
    expect(panel.get_by_test_id("stMetricValue").filter(has_text="USD")).to_have_text("0,00036 USD")
    for label in ("Tokens de entrada", "Tokens de salida", "Tiempo total", "Primer token", "Coste"):
        expect(panel.get_by_text(label, exact=True)).to_be_visible()
    expect(panel.get_by_text("Versión del prompt: v1")).to_be_visible()


def test_the_choices_of_the_form_reach_the_model_as_another_prompt(form, model):
    choose(form, "Tipo de proyecto", "Pipeline de datos")
    main(form).get_by_text("Detallado", exact=True).click()
    main(form).get_by_text("Texto narrativo", exact=True).click()
    choose(form, "Versión del prompt", "v2")
    say(form, BODY["description"], turn=1)

    expect(sidebar(form).get_by_text("Versión del prompt: v2")).to_be_visible()
    choices = {"project_type": "data_pipeline", "detail_level": "detailed", "output_format": "narrative"}
    assert model == [prompt_of("v2", **choices)]


def test_a_message_that_is_too_short_shows_the_problem_and_calls_no_model(form, model):
    message_box(form).fill("No")
    submit(form)

    alert = main(form).get_by_role("alert")
    expect(alert).to_contain_text("No se pudo generar la estimación")
    expect(alert).to_contain_text("/transcript")
    expect(message_box(form)).to_have_value("No")  # sigue ahí para corregirlo
    assert model == []
