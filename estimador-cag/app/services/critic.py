"""El crítico del patrón Actor-Critic-Boss: coteja una estimación ajena con lo que se pidió.

Es una segunda pregunta con otro prompt, sin las instrucciones ni los ejemplos con los
que se escribió la estimación: quien la escribió ya creía que estaba bien. Recibe lo que
sabe la conversación y la estimación, y devuelve un cotejo como datos. No toca la
conversación ni decide qué es un defecto; eso es del boss (`app/boss.py`).
"""

from app.config import get_settings
from app.prompts.loader import CRITIC
from app.schemas.estimation import TurnRequest
from app.schemas.result import Estimation
from app.schemas.review import Audit
from app.services.aside import ask_aside
from app.sessions import Session

VERSION, MAX_TOKENS = "v1", 1500
# Caracteres que se leen de cada documento y de cada mensaje anterior.
EXCERPT = 8_000


def audit(
    session: Session, request: TurnRequest, estimation: Estimation
) -> tuple[Audit | None, float | None]:
    """Cotejar una estimación con lo que sabe la conversación.

    `session` es la conversación con la que se preguntó, ya con los documentos
    del turno. Devuelve el cotejo, `None` si no se ha podido obtener, y lo
    que ha costado.
    """
    settings = get_settings()
    return ask_aside(
        CRITIC,
        VERSION,
        {
            "message": request.description,
            "earlier": [turn.user for turn in session.history.turns],
            "agreements": [anchor.text for anchor in session.history.anchors],
            "summary": session.history.summary,
            "metadata": session.metadata,
            "documents": [d for d in session.documents.values() if d.text],
            "excerpt": EXCERPT,
            "project_type": request.project_type.value,
            "estimation": estimation,
        },
        Audit,
        model=settings.critic_model or settings.llm_model,
        max_tokens=MAX_TOKENS,
    )
