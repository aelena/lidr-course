"""A model that costs nothing and still reacts to what it is told.

It only knows one project, the padel club, and looks for a few words in what it
receives. That is enough to tell whether a document, an earlier message or the
memory reached it: it answers from the prompt and from nothing else.
"""

import json
import re

from app.sessions import ProjectUpdate
from tests.conftest import DRAFT


def _phase(name: str, covers: str, profile: str, hours: int) -> dict:
    return {"name": name, "covers": covers, "profile": profile, "hours": hours, "assumptions": ["Una sede."]}


def estimate(system: str, messages: list[dict]) -> str:
    """The estimation of the project as the whole conversation leaves it."""
    said = " ".join(str(message["content"]) for message in messages)
    known = said + system.partition("<project_metadata>")[2]
    design, app, backend, qa = DRAFT["phases"]
    phases = [design, app, backend]
    if "SAP" in known:
        phases.append(_phase("Integración con SAP", "Envío nocturno de las facturas.", "analysis", 40))
    if "Keycloak" in known:
        phases.append(_phase("Acceso con Keycloak", "Inicio de sesión único.", "development", 25))
    if "sin pagos" in said.casefold():
        phases[2] = _phase("Backend de reservas", "Pistas y horarios.", "development", 45)
    title = "Alcotán" if "Alcotán" in known else DRAFT["title"]
    return json.dumps(DRAFT | {"title": title, "phases": [*phases, qa]}, ensure_ascii=False)


NAMES = ("Flutter", "Stripe", "SAP Business One", "Keycloak")


def facts(question: str) -> str:
    """What the last message and its documents change in the memory."""
    message = re.search(r"<client_message>(.*)</client_message>", question, re.DOTALL)[1]
    documents = " ".join(re.findall(r"<document [^>]*>(.*?)</document>", question, re.DOTALL))
    unpaid = "sin pagos" in message.casefold()
    known = [name for name in NAMES if name in message + documents]
    scope = json.loads(re.search(r"<notes>(.*)</notes>", question, re.DOTALL)[1])["agreed_scope"]
    if documents:
        scope = f"{scope} Con facturas en SAP Business One y acceso con Keycloak."
    elif unpaid:
        scope = "Reserva de pistas, sin pagos. Con acceso con Keycloak y SAP Business One."
    elif not scope:
        scope = "App para que los socios reserven pista y paguen la cuota."
    return ProjectUpdate(
        project_name="Alcotán" if "Alcotán" in message + documents else None,
        assumed_team_size=3,
        technologies_added=[] if unpaid else known,
        technologies_dropped=["Stripe"] if unpaid else [],
        agreed_scope=scope,
    ).model_dump_json()
