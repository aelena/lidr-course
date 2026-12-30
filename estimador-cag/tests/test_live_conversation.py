"""Una conversación con un modelo real: ¿conserva el hilo, los hechos y los documentos?
Se omite salvo con RUN_LLM_EVAL=1: necesita la API key de `.env` y gasta tokens."""

import pytest

from tests.conftest import RUN_LLM_EVAL
from tests.files import docx, pdf, scan

pytestmark = pytest.mark.skipif(not RUN_LLM_EVAL, reason="set RUN_LLM_EVAL=1 to call the LLM")

URL = "/api/v1/sessions"
PADEL = "Una app en Flutter para que los socios de un club de pádel reserven pista y paguen con Stripe."
SPEC = "Especificación del proyecto Alcotán.\nLas facturas se envían cada noche a SAP Business One."


@pytest.fixture
def say(client):
    session_id = client.post(URL).json()["session_id"]

    def send(transcript: str, *files: tuple[str, bytes]) -> dict:
        response = client.post(
            f"{URL}/{session_id}/estimate",
            data={"transcript": transcript, "project_type": "mobile_app"},
            files=[("attachments", file) for file in files] or None,
        )
        assert response.status_code == 200, response.text
        return response.json()

    return send


def words_of(body: dict) -> str:
    """Los nombres y contenidos de las fases, que es lo que se estima."""
    return " ".join(f"{p['name']} {p['covers']}" for p in body["estimation"]["phases"]).casefold()


def test_the_conversation_keeps_the_thread(say):
    first = say(PADEL)
    facts = first["session"]["project_metadata"]
    assert facts["project_name"] is None  # nadie le ha puesto nombre todavía
    assert {"Flutter", "Stripe"} <= set(facts["mentioned_technologies"])

    second = say("Os adjunto la especificación.", ("spec.pdf", pdf(SPEC)))
    assert "sap" in words_of(second) and "sap" not in words_of(first)
    assert second["estimation"]["total_hours"] > first["estimation"]["total_hours"]
    assert "Alcotán" in second["session"]["project_metadata"]["project_name"]

    third = say("Al final no habrá pagos: quitad Stripe.")
    facts = third["session"]["project_metadata"]
    assert "stripe" not in words_of(third) and "sap" in words_of(third)
    assert "Stripe" not in facts["mentioned_technologies"] and "Flutter" in facts["mentioned_technologies"]
    assert "Alcotán" in third["estimation"]["title"]


def test_a_message_that_changes_nothing_leaves_the_hours_as_they_were(say):
    before = say(PADEL)["estimation"]

    assert say("Perfecto, gracias. Dejadlo así.")["estimation"]["total_hours"] == before["total_hours"]


def test_the_name_is_remembered_once_its_turn_has_left_the_window(say, monkeypatch, spending, client):
    monkeypatch.setattr(spending, "max_turns", 1)
    session_id = client.post(URL).json()["session_id"]
    for text in (f"Proyecto Alcotán. {PADEL}", "Añadid un panel web de administración.", "Y notificaciones push."):
        body = client.post(f"{URL}/{session_id}/estimate", data={"transcript": text}).json()

    assert body["session"]["turns_in_history"] == 1
    assert "Alcotán" in body["estimation"]["title"]


def test_what_left_the_window_survives_in_the_anchors_and_the_summary(
    say, monkeypatch, spending, client
):
    """El detalle de los guantes no es un hecho de la memoria: solo puede venir del resumen."""
    monkeypatch.setattr(spending, "max_turns", 1)
    session_id = client.post(URL).json()["session_id"]
    for text in (
        f"{PADEL} El presupuesto está cerrado en 30.000 €. Los utilleros trabajan con guantes, "
        "así que su pantalla necesita botones muy grandes.",
        "Añadid un panel web de administración.",
        "Y notificaciones push.",
    ):
        body = client.post(f"{URL}/{session_id}/estimate", data={"transcript": text}).json()

    session = body["session"]
    assert session["agreements"] == ["El presupuesto está cerrado en 30.000 €."]
    assert "guantes" in session["summary"].casefold() and "panel" in session["summary"].casefold()


def test_the_reader_changes_the_words_and_not_the_hours(client):
    """Las mismas fases contadas a dos lectores: ni se parecen mucho ni cuestan distinto."""
    asked = f"{PADEL} El backend va en Docker, con una cola de Kafka."
    bodies = {}
    for tier in ("executive", "developer"):
        session_id = client.post(URL).json()["session_id"]
        form = {"transcript": asked, "project_type": "mobile_app", "tier": tier}
        bodies[tier] = client.post(f"{URL}/{session_id}/estimate", data=form).json()

    hours = [body["estimation"]["total_hours"] for body in bodies.values()]
    assert "kafka" in words_of(bodies["developer"]) and "kafka" not in words_of(bodies["executive"])
    assert max(hours) < 1.4 * min(hours)


def test_a_reviewed_estimation_covers_what_was_asked_for(client):
    session_id = client.post(URL).json()["session_id"]
    form = {"transcript": f"{PADEL} Con un panel web para recepción.", "project_type": "mobile_app", "review": "true"}
    body = client.post(f"{URL}/{session_id}/estimate", data=form).json()

    assert body["review"]["decision"] in ("accept", "synthesize") and "panel" in words_of(body)
    assert body["session"]["turns"] == 1


def test_a_table_of_a_word_document_counts(say):
    table = [["Módulo", "Tecnología"], ["Acceso", "Keycloak"], ["Contabilidad", "SAP Business One"]]

    body = say(f"{PADEL} Requisitos en el adjunto.", ("requisitos.docx", docx("Integraciones", table=table)))

    assert "sap" in words_of(body) or "keycloak" in words_of(body)


INVOICES = "Las facturas se envian\ncada noche a SAP Business One."


@pytest.mark.parametrize(
    ("model", "content"),
    [
        ("gpt-4o-mini", pdf(INVOICES)),
        # gpt-4o-mini sabe transcribir un escaneado, pero al estimar lo pasa por alto (0 de 5).
        ("gpt-4o", scan(INVOICES)),
    ],
    ids=["text", "scan"],
)
def test_in_upload_mode_the_model_reads_the_file(say, monkeypatch, spending, model, content):
    monkeypatch.setattr(spending, "attachment_mode", "upload")
    monkeypatch.setattr(spending, "llm_model", model)

    body = say(f"{PADEL} Requisitos en el adjunto.", ("spec.pdf", content))

    assert body["session"]["documents"][0]["route"] == "upload"
    assert "sap" in words_of(body)
