"""El resumen acumulado de los turnos que han salido de la ventana.

La ventana olvida de golpe; el resumen olvida poco a poco. Cada vez que salen turnos
se funden con el resumen que había en uno nuevo que lo sustituye: hay un solo texto por
conversación, de tamaño acotado, y no una cadena de resúmenes.

Lo escribe un modelo, así que puede perder o torcer un matiz. Por eso no es la única
red: los hechos van en la memoria, los compromisos en las anclas y el resumen recoge lo
demás. Si no se puede escribir, el anterior sigue valiendo y los turnos se quedan
pendientes para el próximo intento.
"""

import structlog
from pydantic import BaseModel, ConfigDict

from app.config import get_settings
from app.guardrails.input import injection_in
from app.prompts.loader import CONVERSATION_SUMMARY
from app.schemas.result import Estimation, Prose
from app.services.aside import ask_aside
from app.sessions import ConversationHistory, Turn

log = structlog.get_logger()

VERSION, MAX_TOKENS, WORDS = "v1", 700, 180
# Caracteres de cada mensaje que se leen: el acta de una reunión puede tener veinte mil.
EXCERPT = 6_000


class Summary(BaseModel):
    """Lo que escribe el modelo al resumir."""

    model_config = ConfigDict(
        json_schema_extra={"description": "The running summary of the conversation."}
    )

    summary: Prose


def _readable(turn: Turn) -> dict[str, str | Estimation]:
    """Un turno para el prompt: el mensaje y la estimación como datos, no como JSON."""
    return {"message": turn.user, "estimation": Estimation.model_validate_json(turn.assistant)}


def condense(history: ConversationHistory) -> tuple[ConversationHistory, float | None]:
    """El historial con sus turnos pendientes ya resumidos, y lo que ha costado.

    Si no hay ninguno pendiente no se llama al modelo. Si el resumen no se puede usar,
    devuelve el historial como estaba.
    """
    if not history.pending:
        return history, 0.0
    settings = get_settings()
    written, cost = ask_aside(
        CONVERSATION_SUMMARY,
        VERSION,
        {
            "summary": history.summary,
            "turns": [_readable(turn) for turn in history.pending],
            "words": WORDS,
            "excerpt": EXCERPT,
        },
        Summary,
        model=settings.memory_model or settings.llm_model,
        max_tokens=MAX_TOKENS,
    )
    if written is None:
        return history, cost
    # Acaba en el system prompt: no merece más confianza que lo que dijo el cliente.
    if found := injection_in(written.summary):
        log.warning("conversation_summary_refused", fragment=found[:80])
        return history, cost
    log.info(
        "conversation_summarised",
        turns=len(history.pending),
        chars=len(written.summary),
        anchors=len(history.anchors),
    )
    return history.summarised(written.summary), cost
