"""Cómo maneja la página un usuario: por los textos que lee, no por su HTML."""

from playwright.sync_api import Locator, Page, expect

SUBMIT = "Generar estimación"
FIRST, NEXT = "Transcripción o descripción del proyecto", "Qué cambia en el proyecto"
FILE_INPUT = "[data-testid=stFileUploader] input[type=file]"


def main(page: Page) -> Locator:
    return page.get_by_test_id("stMain")


def sidebar(page: Page) -> Locator:
    return page.get_by_test_id("stSidebar")


def message_box(page: Page, label: str = FIRST) -> Locator:
    return page.get_by_role("textbox", name=label)


def submit(page: Page) -> None:
    page.get_by_role("button", name=SUBMIT).click()


def choose(page: Page, selectbox: str, option: str) -> None:
    """Elegir una opción de un selectbox de Streamlit por los textos que lee un usuario."""
    page.get_by_role("combobox", name=selectbox).click()
    page.get_by_role("option", name=option, exact=True).click()


def turns_are(page: Page, kept: int, of: int = 6) -> None:
    """Esperar a que la conversación tenga unos turnos: la página ha acabado con el último."""
    expect(sidebar(page).get_by_text(f"Historial: {kept} de {of} turnos.")).to_be_visible()


def say(page: Page, text: str, *, turn: int, delay: float = 0) -> None:
    """Enviar el mensaje número `turn` y esperar a que estén su estimación y sus hechos."""
    box = message_box(page, FIRST if turn == 1 else NEXT)
    if delay:
        box.press_sequentially(text, delay=delay)
    else:
        box.fill(text)
    submit(page)
    turns_are(page, turn)
