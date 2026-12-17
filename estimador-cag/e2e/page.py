"""How a user handles the page: by the texts they read, not by its HTML."""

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
    """Pick an option of a Streamlit selectbox by the texts a user reads."""
    page.get_by_role("combobox", name=selectbox).click()
    page.get_by_role("option", name=option, exact=True).click()


def turns_are(page: Page, kept: int, of: int = 6) -> None:
    """Wait until the conversation has a number of turns: the page is done with the last one."""
    expect(sidebar(page).get_by_text(f"Historial: {kept} de {of} turnos.")).to_be_visible()


def say(page: Page, text: str, *, turn: int, delay: float = 0) -> None:
    """Send the message number `turn` and wait until its estimation and its facts are in."""
    box = message_box(page, FIRST if turn == 1 else NEXT)
    if delay:
        box.press_sequentially(text, delay=delay)
    else:
        box.fill(text)
    submit(page)
    turns_are(page, turn)
