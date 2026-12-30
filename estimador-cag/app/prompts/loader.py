"""Escribe los prompts del servicio a partir de plantillas Jinja2 versionadas.

Un prompt vive en disco como `app/prompts/<caso de uso>/<versión>/`:

    system.j2        lo que se le dice al modelo antes de la petición
    user.j2          el bloque que envuelve lo que envió el usuario
    conversation.j2  lo que se le dice además dentro de una conversación
    examples.j2      los ejemplos few-shot, que incluye system.j2
    examples.json    los datos de esos ejemplos, como `Example` (opcional)

Una versión es una carpeta y no se edita una vez en uso: un cambio en el prompt
es una carpeta nueva. Cada versión se carga desde la suya, así que sus plantillas
se incluyen unas a otras por su nombre y copiar `v1/` a `v2/` no obliga a cambiar
ninguna ruta.
"""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

import structlog
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pydantic import BaseModel, TypeAdapter

from app.render import thousands
from app.schemas.result import LIMITS, PROFILES, RATES, Example
from app.sessions import Session
from app.tiers import Tier

log = structlog.get_logger()

PROMPTS_DIR = Path(__file__).parent
ESTIMATION, PROJECT_FACTS = "estimation", "project_facts"
CONVERSATION_SUMMARY, CRITIC = "conversation_summary", "critic"
DEFAULT_VERSION = "v1"
ROLES = ("system", "user")
_EXAMPLES = TypeAdapter(list[Example])


class UnknownPromptVersionError(LookupError):
    """Ninguna carpeta contiene esa versión del prompt."""

    def __init__(self, use_case: str, version: str) -> None:
        known = ", ".join(prompt_versions(use_case)) or "none"
        super().__init__(f"Unknown version '{version}' of the {use_case} prompt. Known: {known}.")
        self.use_case, self.version = use_case, version


def prompt_versions(use_case: str = ESTIMATION) -> list[str]:
    """Las versiones de un prompt que hay en disco, de la más antigua a la más nueva."""
    folders = (PROMPTS_DIR / use_case).glob("*/system.j2")
    return sorted(template.parent.name for template in folders)


def load_examples(use_case: str = ESTIMATION, version: str = DEFAULT_VERSION) -> list[Example]:
    """Los ejemplos few-shot de una versión; ninguno si no tiene examples.json.

    Se leen con el schema que tiene que rellenar el modelo, así que un ejemplo nunca
    puede enseñar una forma que se rechazaría en una respuesta.
    """
    path = PROMPTS_DIR / use_case / version / "examples.json"
    return _EXAMPLES.validate_json(path.read_bytes()) if path.is_file() else []


@lru_cache
def _environment(use_case: str, version: str) -> Environment:
    """Las plantillas de una versión. El nombre se comprueba con las carpetas que hay en
    disco antes de usarlo como ruta."""
    if version not in prompt_versions(use_case):
        raise UnknownPromptVersionError(use_case, version)
    environment = Environment(
        loader=FileSystemLoader(PROMPTS_DIR / use_case / version),
        undefined=StrictUndefined,  # una errata en una plantilla rompe el render, no la respuesta
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,  # los prompts son texto plano, no HTML
    )
    environment.filters["thousands"] = thousands
    environment.globals |= {
        "examples": load_examples(use_case, version),
        "rates": RATES,
        "profiles": PROFILES,
        "limits": LIMITS,
    }
    return environment


def fingerprint(text: str) -> str:
    """Nombre corto y estable de un prompt ya escrito, para encontrarlo en los logs."""
    return sha256(text.encode()).hexdigest()[:12]


def render_prompt(use_case: str, version: str, context: dict[str, Any]) -> tuple[str, str]:
    """Escribir la pareja (system, user) de un prompt y dejar en el log un rastro de ella."""
    environment = _environment(use_case, version)
    system, user = (
        environment.get_template(f"{role}.j2").render(context).strip() for role in ROLES
    )
    log.info(
        "prompt_rendered",
        use_case=use_case,
        prompt_version=version,
        system_sha256=fingerprint(system),
        user_sha256=fingerprint(user),
        system_chars=len(system),
        user_chars=len(user),
    )
    return system, user


def render_estimation_prompt(
    request: BaseModel, version: str = DEFAULT_VERSION, session: Session | None = None
) -> tuple[str, str]:
    """Los mensajes system y user que piden al modelo una estimación.

    Los campos de la petición son las variables de las plantillas, y los enums, sus
    valores. El mensaje de sistema depende solo de las opciones de la petición, nunca
    de la descripción, así que se repite de una llamada a otra.

    En una conversación termina con los hechos del proyecto y con lo que queda de los
    turnos que ya no viajan (compromisos y resumen), y los documentos van con el mensaje
    de usuario. La audiencia es la que lleva la sesión: quien llama la ha decidido antes.

    Lo que cambia de un turno a otro va al final para que todo lo que se repite siga siendo un
    prefijo, que es lo que los proveedores pueden cachear.
    """
    conversation = {
        "metadata": session and session.metadata,
        "documents": [*session.documents.values()] if session else [],
        "follow_up": bool(session and session.history.total),
        "agreements": [anchor.text for anchor in session.history.anchors] if session else [],
        "summary": session.history.summary if session else "",
        "tier": session.audience.tier if session else Tier.DEFAULT,
    }
    return render_prompt(ESTIMATION, version, request.model_dump(mode="json") | conversation)
