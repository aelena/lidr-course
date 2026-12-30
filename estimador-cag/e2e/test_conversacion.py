"""Una conversación entera en el navegador, y lo que solo deja ver el DevTools Protocol."""

import os
import re
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Page, expect

from e2e.cdp import Console, Recorder, Traffic, choose_files
from e2e.conftest import RESULTS
from e2e.page import FILE_INPUT, choose, main, message_box, say, sidebar, submit, turns_are
from tests.files import pdf, scan

PADEL = "Una app en Flutter para que los socios de un club de pádel reserven pista y paguen la cuota con Stripe."
SPEC = (
    "Especificación técnica del proyecto Alcotán.\n"
    "Las facturas se envían cada noche a SAP Business One.\n"
    "Los socios entran con Keycloak."
)
# Con E2E_FILM=1 la conversación se teclea a velocidad humana y deja tiempo para leer.
FILM = os.getenv("E2E_FILM") == "1"


@pytest.fixture
def spec(tmp_path):
    path = tmp_path / "especificacion.pdf"
    path.write_bytes(pdf(SPEC))
    return path


def attach(page: Page, cdp, *paths) -> None:
    page.locator(FILE_INPUT).wait_for(state="attached")
    choose_files(cdp, FILE_INPUT, *paths)
    for path in paths:
        expect(page.get_by_role("button", name=f"Remove {path.name}")).to_be_visible()


def read(page: Page, *, last: bool = False) -> None:
    """Al grabar, bajar a la estimación, quedarse un rato y, si queda conversación, volver."""
    if not FILM:
        return
    page.mouse.move(800, 700)
    for step in (90,) if last else (90, -90):
        for _ in range(6):
            page.mouse.wheel(0, step)
            page.wait_for_timeout(40)
        page.wait_for_timeout(2500 if step > 0 else 500)


def total_of(page: Page):
    return main(page).get_by_role("table").first.get_by_role("row").last


def test_three_turns_with_a_document_and_the_memory_in_sight(form, cdp, model, spec, shot):
    """El entregable de la sesión. Deja también la película de la conversación."""
    delay, memory, recorder = 18 * FILM, sidebar(form), Recorder(cdp)
    if FILM:
        form.set_viewport_size({"width": 1440, "height": 1000})
        form.wait_for_timeout(1000)  # si no, el primer fotograma tiene el tamaño anterior
    with recorder.filming():
        expect(memory.get_by_text("Nombre: —")).to_be_visible()
        choose(form, "Tipo de proyecto", "App móvil")
        say(form, PADEL, turn=1, delay=delay)
        expect(memory).to_contain_text("Tecnologías: Flutter Stripe")
        expect(total_of(form)).to_contain_text("250")
        read(form)

        attach(form, cdp, spec)
        say(form, "Os adjunto la especificación del cliente.", turn=2, delay=delay)
        expect(memory.get_by_text("Nombre: Alcotán")).to_be_visible()
        expect(memory).to_contain_text("especificacion.pdf")
        expect(main(form).get_by_role("heading", name="Estimación: Alcotán")).to_be_visible()
        expect(main(form).get_by_role("table").first).to_contain_text("Integración con SAP")
        expect(total_of(form)).to_contain_text("315")
        read(form)

        say(form, "Al final irá sin pagos: quitad Stripe.", turn=3, delay=delay)
        expect(memory.get_by_text(re.compile("^Tecnologías:"))).not_to_contain_text("Stripe")
        expect(memory.get_by_text("Nombre: Alcotán")).to_be_visible()
        expect(total_of(form)).to_contain_text("290")
        read(form, last=True)

    expect(main(form).get_by_test_id("stExpander")).to_have_count(2)  # los dos turnos anteriores
    # El documento va una vez en cada una de las dos últimas llamadas, aunque se adjuntó una.
    assert [call["user"].count("cada noche a SAP") for call in model] == [0, 1, 1]
    assert len(recorder) > 5
    recorder.save(RESULTS / "conversacion.mp4", RESULTS / "conversacion.gif")
    shot("03-conversacion")


def test_a_review_sends_the_draft_back_and_shows_its_rounds(form, model, shot):
    form.get_by_text("Revisión crítica", exact=True).click()
    say(form, PADEL, turn=1)

    main(form).get_by_text("Revisión crítica: superada (2 borradores)").click()
    expect(main(form).get_by_text("Ronda 1 · 250 horas · devuelta con sus defectos")).to_be_visible()
    expect(main(form).get_by_text("Ronda 2 · 280 horas · aceptada · es la que ves")).to_be_visible()
    expect(total_of(form)).to_contain_text("280")
    assert len(model) == 2
    shot("05-revision")


def test_an_earlier_turn_can_be_read_again(form):
    say(form, PADEL, turn=1)
    say(form, "Sin pagos.", turn=2)

    earlier = main(form).get_by_test_id("stExpander")
    expect(earlier).to_contain_text("Turno 1")
    expect(earlier.get_by_role("table")).not_to_be_visible()
    earlier.locator("summary").click()

    expect(earlier.get_by_role("table")).to_contain_text("12.900")


def test_a_new_conversation_forgets_everything(form, model):
    say(form, f"Alcotán: {PADEL}", turn=1)
    expect(sidebar(form).get_by_text("Nombre: Alcotán")).to_be_visible()

    sidebar(form).get_by_role("button", name="Nueva conversación").click()

    expect(sidebar(form).get_by_text("Nombre: —")).to_be_visible()
    expect(main(form).get_by_role("table")).to_have_count(0)
    turns_are(form, 0)
    assert len(model) == 1


def test_two_tabs_are_two_conversations(form, context, form_url):
    other = context.new_page()
    other.goto(form_url)
    message_box(other).wait_for()

    say(form, f"Alcotán: {PADEL}", turn=1)
    other.reload()

    expect(sidebar(other).get_by_text("Nombre: —")).to_be_visible()


def test_a_scan_is_refused_and_the_message_is_kept(form, cdp, model, tmp_path, shot):
    path = tmp_path / "escaneado.pdf"
    path.write_bytes(scan("Texto en una imagen"))
    message_box(form).fill(PADEL)
    attach(form, cdp, path)
    submit(form)

    alert = main(form).get_by_role("alert")
    expect(alert).to_contain_text("'escaneado.pdf' has no text to read")
    expect(message_box(form)).to_have_value(PADEL)
    assert model == []
    shot("04-adjunto-rechazado")


def test_an_impatient_double_click_sends_one_message(form, model):
    message_box(form).fill(PADEL)
    form.get_by_role("button", name="Generar estimación").dblclick()

    turns_are(form, 1)
    expect(main(form).get_by_role("alert")).to_have_count(0)
    expect(main(form).get_by_test_id("stExpander")).to_have_count(0)


# --- por el DevTools Protocol --------------------------------------------------------------


def test_the_browser_only_talks_to_the_form(form, cdp, api_url, form_url, spec):
    """Ni con la API ni con el proveedor: la página no conoce ni key ni otra dirección."""
    traffic = Traffic(cdp)
    form.reload()
    attach(form, cdp, spec)
    say(form, PADEL, turn=1)

    assert traffic.hosts == {urlsplit(form_url).netloc}
    assert urlsplit(api_url).netloc not in traffic.hosts
    assert "test-key" not in form.content()


def test_the_page_leaves_no_errors_in_the_console(form, cdp):
    console = Console(cdp)
    form.reload()
    say(form, PADEL, turn=1)

    assert console.errors == []


def test_it_works_on_a_phone(form, cdp, shot):
    cdp.send(
        "Emulation.setDeviceMetricsOverride",
        {"width": 390, "height": 844, "deviceScaleFactor": 2, "mobile": True},
    )
    form.reload()
    message_box(form).fill(PADEL)
    submit(form)

    expect(main(form).get_by_role("table")).to_contain_text("12.900")
    # No sobresale nada: la página nunca es más ancha que la pantalla.
    assert form.evaluate("document.documentElement.scrollWidth") <= 390


def test_it_works_on_a_slow_network(form, cdp):
    cdp.send("Network.enable")
    cdp.send(
        "Network.emulateNetworkConditions",
        {"offline": False, "latency": 400, "downloadThroughput": 50_000, "uploadThroughput": 20_000},
    )

    say(form, PADEL, turn=1)

    expect(main(form).get_by_role("table")).to_contain_text("12.900")
