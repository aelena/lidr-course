"""Un modelo que no cuesta nada y aun así reacciona a lo que se le dice.

Solo conoce un proyecto, el club de pádel, y busca unas pocas palabras en lo que
recibe. Basta para saber si le ha llegado un documento, un mensaje anterior o la
memoria: responde a partir del prompt y de nada más.
"""

import json
import re

from app.schemas.review import Audit
from app.sessions import ProjectUpdate
from tests.conftest import DRAFT


def _phase(name: str, covers: str, profile: str, hours: int) -> dict:
    return {"name": name, "covers": covers, "profile": profile, "hours": hours, "assumptions": ["Una sede."]}


def estimate(system: str, messages: list[dict]) -> str:
    """La estimación del proyecto tal como lo deja la conversación entera."""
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
    if "An independent reviewer found" in said:
        qa = qa | {"hours": 60}
    title = "Alcotán" if "Alcotán" in known else DRAFT["title"]
    return json.dumps(DRAFT | {"title": title, "phases": [*phases, qa]}, ensure_ascii=False)


def audit(question: str) -> str:
    """El cotejo del crítico: las pruebas le parecen cortas hasta que el actor las amplía."""
    phases = [
        {"phase": int(number), "answers_to": "delivery",
         "usual_hours_min": 70 if "QA" in name else int(hours), "usual_hours_max": 90 if "QA" in name else int(hours)}
        for number, name, hours in re.findall(r"Phase (\d+): (.*) \((\d+) hours", question)
    ]  # fmt: skip
    return Audit(ruled_out=[], requirements=[], phases=phases).model_dump_json()


NAMES = ("Flutter", "Stripe", "SAP Business One", "Keycloak")


def facts(question: str) -> str:
    """Lo que el último mensaje y sus documentos cambian en la memoria."""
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
