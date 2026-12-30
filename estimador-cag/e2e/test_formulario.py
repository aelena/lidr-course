"""What only a browser can tell: that the page a user sees works, from the form to the rendered answer."""

from playwright.sync_api import Page, expect

from app.prompts.loader import render_estimation_prompt
from app.schemas.estimation import EstimationRequest
from tests.conftest import BODY

SUBMIT = "Generar estimación"
DESCRIPTION = "Descripción del proyecto"


def description_box(page: Page):
    return page.get_by_role("textbox", name=DESCRIPTION)


def fill(page: Page, description: str = BODY["description"]) -> None:
    description_box(page).fill(description)


def submit(page: Page) -> None:
    page.get_by_role("button", name=SUBMIT).click()


def choose(page: Page, selectbox: str, option: str) -> None:
    """Pick an option of a Streamlit selectbox by the texts a user reads."""
    page.get_by_role("combobox", name=selectbox).click()
    page.get_by_role("option", name=option, exact=True).click()


def main(page: Page):
    return page.get_by_test_id("stMain")


def sidebar(page: Page):
    return page.get_by_test_id("stSidebar")


def test_the_page_is_a_form_with_the_four_fields_of_the_contract(form, shot):
    expect(form.get_by_role("heading", name="Estimador CAG")).to_be_visible()
    expect(description_box(form)).to_be_editable()
    expect(form.get_by_role("combobox", name="Tipo de proyecto")).to_be_visible()
    for option in ("Resumen", "Medio", "Detallado", "Tabla de fases", "Lista de partidas", "Texto narrativo"):
        expect(main(form).get_by_text(option, exact=True)).to_be_visible()
    expect(form.get_by_test_id("stChatInput")).to_have_count(0)
    shot("01-formulario")


def test_a_submitted_form_shows_the_estimation_as_a_rendered_table(form, model, shot):
    fill(form)
    choose(form, "Tipo de proyecto", "App móvil")
    submit(form)

    expect(main(form).get_by_role("heading", name="Estimación: App de Reservas del Club de Pádel")).to_be_visible()
    table = main(form).get_by_role("table")
    expect(table.get_by_role("row")).to_have_count(6)  # header, four phases and the total
    expect(table).to_contain_text("12.900")
    closing = main(form).get_by_role("listitem")
    expect(closing).to_have_count(8)  # team, duration, confidence, caveat and what each phase covers
    expect(closing.first).to_contain_text("Equipo recomendado:")
    assert [call["user"] for call in model] == [render_estimation_prompt(EstimationRequest(**BODY))[1]]
    shot("02-estimacion")


def test_the_sidebar_reports_the_call_once_the_stream_ends(form):
    fill(form)
    submit(form)

    panel = sidebar(form)
    expect(panel.get_by_text("Tokens de entrada")).to_be_visible()
    expect(panel).to_contain_text("1.390")
    expect(panel).to_contain_text("163")
    expect(panel.get_by_test_id("stMetricValue").filter(has_text="USD")).to_have_text("0,00031 USD")
    for label in ("Tokens de entrada", "Tokens de salida", "Tiempo total", "Primer token", "Coste"):
        expect(panel.get_by_text(label, exact=True)).to_be_visible()
    expect(panel.get_by_text("Versión del prompt: v1")).to_be_visible()


def test_the_choices_of_the_form_reach_the_model_as_another_prompt(form, model, shot):
    fill(form)
    choose(form, "Tipo de proyecto", "Pipeline de datos")
    main(form).get_by_text("Detallado", exact=True).click()
    main(form).get_by_text("Texto narrativo", exact=True).click()
    choose(form, "Versión del prompt", "v2")
    submit(form)

    expect(sidebar(form).get_by_text("Versión del prompt: v2")).to_be_visible()
    request = EstimationRequest(
        **{**BODY, "project_type": "data_pipeline", "detail_level": "detailed", "output_format": "narrative"}
    )
    system, user = render_estimation_prompt(request, "v2")
    assert model == [{"system": system, "user": user}]
    shot("03-otra-version")


def test_a_description_that_is_too_short_shows_the_problem_and_calls_no_model(form, model, shot):
    fill(form, "Una web")
    submit(form)

    alert = main(form).get_by_role("alert")
    expect(alert).to_contain_text("No se pudo generar la estimación")
    expect(alert).to_contain_text("/description")
    assert model == []
    shot("04-descripcion-corta")


def test_the_estimation_stays_after_a_reload_of_the_script_and_goes_with_a_new_one(form, model):
    fill(form)
    submit(form)
    heading = main(form).get_by_role("heading", name="Estimación: App de Reservas del Club de Pádel")
    expect(heading).to_be_visible()

    sidebar(form).get_by_role("button", name="Nueva estimación").click()

    expect(heading).to_have_count(0)
    expect(sidebar(form).get_by_text("Todavía no se ha llamado al modelo")).to_be_visible()
    assert len(model) == 1
