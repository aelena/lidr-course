"""Para quién se escribe la estimación, deducido de la conversación.

El mismo trabajo se cuenta de otra forma a un comité de dirección, a quien lleva el
proyecto y a quien lo va a programar. El tier cambia el vocabulario y en qué se
insiste, nunca las horas, el formato ni el nivel de detalle: eso lo elige el cliente.

La decisión es una cadena de reglas por orden de precedencia, y devuelve también el
nombre de la regla que ha decidido, para poder explicarla en la página y en el log:

1. El tier que pide la petición manda siempre (`explicit`).
2. Si no, la primera regla que se cumple con el mensaje o con la memoria.
3. Si no, el que ya tenía la conversación (`inherited`): "sin pagos" no dice nada de
   quién lee, y el tono no debe ir y venir de un turno a otro.
4. Si no hay nada, `default`.

Todo el módulo es puro: ni modelo, ni log, ni configuración.
"""

import re
from collections.abc import Callable
from enum import StrEnum
from typing import TYPE_CHECKING, NamedTuple

from app.anchors import reasons_in

if TYPE_CHECKING:
    from app.sessions import ProjectMetadata


class Tier(StrEnum):
    """A quién se dirige la estimación."""

    EXECUTIVE = "executive"
    PM = "pm"
    DEVELOPER = "developer"
    DEFAULT = "default"


class Audience(NamedTuple):
    """El tier de un turno y la regla que lo decidió."""

    tier: Tier = Tier.DEFAULT
    rule: str = "default"


class TierRule(NamedTuple):
    """Una regla: su nombre, el tier que da y cuándo se cumple."""

    name: str
    tier: Tier
    holds: Callable[[str, ProjectMetadata], bool]


SMALL_TEAM, TECHNICAL_TERMS = 2, 2

# "para el comité", "lo va a leer el CTO": quién lee, dicho por el cliente.
_READS = r"\b(para|dirigid[oa] al?|present\w+ al?|(leer|ver|revisar)\w* (el|la|los|las)|for|to)\b[^.;\n]{0,25}?\b"


def _mentions(readers: str) -> Callable[[str, ProjectMetadata], bool]:
    pattern = re.compile(rf"{_READS}({readers})\b", re.IGNORECASE)
    return lambda message, _: bool(pattern.search(message))


_TECHNICAL = re.compile(
    r"\b(docker|kubernetes|k8s|microservicios?|microservices?|terraform|helm|grpc|graphql|kafka"
    r"|airflow|spark|rabbitmq|openapi|websockets?|ci/cd|event[- ]sourcing|cqrs|oauth2?|webhooks?)\b",
    re.IGNORECASE,
)


def _committed_to(reason: str) -> Callable[[str, ProjectMetadata], bool]:
    """Si un compromiso aparece en el mensaje, en el alcance o entre las tecnologías."""
    return lambda message, known: any(
        reason in reasons_in(text)
        for text in (message, known.agreed_scope or "", ", ".join(known.mentioned_technologies))
    )


def _technical(message: str, _: ProjectMetadata) -> bool:
    """Un término técnico suelto lo dice cualquiera; dos distintos, quien va a programar."""
    return len({term.casefold() for term in _TECHNICAL.findall(message)}) >= TECHNICAL_TERMS


def _small_team(_: str, known: ProjectMetadata) -> bool:
    return known.assumed_team_size is not None and known.assumed_team_size <= SMALL_TEAM


RULES = (
    TierRule("executive_reader", Tier.EXECUTIVE, _mentions(
        r"comit[eé]|direcci[oó]n|consejo|junta directiva|inversor(es)?|CEO|CFO|gerencia|board|executives?|investors?")),
    TierRule("developer_reader", Tier.DEVELOPER, _mentions(
        r"equipo t[eé]cnico|equipo de desarrollo|desarrollador(es|as)?|programador(es|as)?|CTO|arquitect[oa]s?|developers?|engineers?|engineering")),
    TierRule("pm_reader", Tier.PM, _mentions(
        r"jef[ea]s? de proyecto|project managers?|PMO?|product owner|gestor(es|a)? de proyecto")),
    TierRule("nda_detected", Tier.EXECUTIVE, _committed_to("nda")),
    TierRule("regulatory_context", Tier.EXECUTIVE, _committed_to("compliance")),
    TierRule("technical_audience", Tier.DEVELOPER, _technical),
    TierRule("small_team", Tier.PM, _small_team),
)  # fmt: skip

EXPLICIT, INHERITED = "explicit", "inherited"


def resolve(
    message: str,
    known: ProjectMetadata,
    previous: Audience = Audience(),
    asked: Tier | None = None,
) -> Audience:
    """El tier de un turno.

    `known` es la memoria antes del turno; `previous`, la audiencia del turno anterior.
    Un tier pedido a mano vale solo para su turno: al volver al automático se deduce
    otra vez desde cero, y no se hereda.
    """
    if asked:
        return Audience(asked, EXPLICIT)
    if rule := next((rule for rule in RULES if rule.holds(message, known)), None):
        return Audience(rule.tier, rule.name)
    if previous.rule == EXPLICIT or previous.tier == Tier.DEFAULT:
        return Audience()
    return Audience(previous.tier, INHERITED)
