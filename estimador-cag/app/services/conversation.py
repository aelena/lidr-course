"""Estimar dentro de una conversación: cada turno se responde conociendo los anteriores.

Un turno es el pipeline de `llm_service` con una conversación más larga delante y
una segunda pregunta, más pequeña, detrás: ¿qué hechos del proyecto ha cambiado
esto? La responde un modelo porque los hechos llegan con las palabras del
cliente, en cualquier orden e idioma, y se corrigen después. Puede equivocarse,
así que se le impide hacer daño: solo escribe cambios, lo que escribe se
comprueba y, si falla, el turno sigue con los hechos que había.

El módulo sigue el patrón puro/impuro:

- **Núcleo puro**: qué se pregunta, qué se recuerda de ello, qué cambios de la
  memoria se aceptan y cuál es la conversación siguiente (`advance`). Son
  funciones sin modelo, sin log y sin reloj.
- **Borde impuro**: `learn` llama al modelo y anota el gasto; `_turn` pone los
  efectos en orden (leer, preguntar, guardar) y deja las decisiones al núcleo.

Una conversación solo cambia cuando su turno termina bien, porque guardarla es
el último efecto. Tras un error el cliente puede enviar el mismo mensaje otra vez,
con sus archivos, como si nada hubiera pasado.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import structlog
from pydantic import ValidationError

from app.attachments import PDF, AttachmentError, Upload, read_attachment
from app.config import get_settings
from app.guardrails.input import injection_in, screen
from app.prompts.loader import (
    DEFAULT_VERSION,
    PROJECT_FACTS,
    render_estimation_prompt,
    render_prompt,
)
from app.schemas.estimation import AttachmentInfo, SessionState, TurnRequest
from app.schemas.result import Estimation
from app.services import llm_wrapper
from app.services.budget import record_spend
from app.services.llm_service import EstimationStream, Pipeline, answer_messages, total
from app.services.llm_wrapper import LLMServiceError, Message, completion_cost
from app.sessions import Document, ProjectMetadata, ProjectUpdate, Session, sessions

log = structlog.get_logger()

FACTS_VERSION, FACTS_MAX_TOKENS = "v1", 800
# Caracteres de cada documento nuevo en los que se buscan hechos: se dicen al principio.
FACTS_EXCERPT = 8_000
NAME_WORDS = 6


# ---------------------------------------------------------------------------
# Núcleo puro
# ---------------------------------------------------------------------------


def state_of(session: Session) -> SessionState:
    """Una conversación como la enseña la API: cuánto hay, no qué se dijo."""
    return SessionState(
        session_id=session.session_id,
        turns=session.history.total,
        turns_in_history=len(session.history),
        max_turns=session.history.max_turns,
        project_metadata=session.metadata,
        documents=[
            AttachmentInfo(
                name=document.name,
                route="upload" if document.file_id else "extract",
                chars=len(document.text),
                truncated=document.truncated,
            )
            for document in session.documents.values()
        ],
    )


def question(text: str, documents: Sequence[Document]) -> Message:
    """El mensaje que se pregunta, con los archivos que se subieron para él.

    El texto va primero. Medido con gpt-4o-mini: detrás del texto, el archivo se
    usa; delante, sus tokens se cobran igual y su contenido se ignora.
    """
    files = [
        {"type": "file", "file": {"file_id": document.file_id, "format": PDF}}
        for document in documents
        if document.file_id
    ]
    return {"role": "user", "content": [{"type": "text", "text": text}, *files] if files else text}


def remembered(message: str, documents: Sequence[Document]) -> str:
    """Un mensaje como lo ven los turnos siguientes: nombra sus documentos, no los repite."""
    names = ", ".join(document.name for document in documents)
    return f"{message}\n\n(Attached: {names})" if names else message


def _flat(text: str) -> str:
    return " ".join(text.split()).casefold()


def grounded(
    change: ProjectUpdate, message: str, documents: Sequence[Document]
) -> ProjectUpdate:
    """El cambio, sin un nombre de proyecto que nadie haya dado.

    A los modelos les gusta bautizar un proyecto con su descripción, y un nombre
    equivocado titularía todas las estimaciones siguientes. Uno de verdad es
    corto y alguien lo escribió.
    """
    if not (name := change.project_name):
        return change
    said = _flat(name) in _flat(" ".join([message, *(d.text for d in documents)]))
    unread = any(not d.text for d in documents)  # un escaneado que solo ha visto el modelo
    if (said or unread) and len(name.split()) <= NAME_WORDS:
        return change
    return change.model_copy(update={"project_name": None})


def attach(session: Session, documents: Sequence[Document], limit: int) -> Session:
    """La conversación con unos documentos nuevos, o `AttachmentError` si pasa del límite."""
    ahead = session.with_documents(documents)
    if len(ahead.documents) > limit:
        raise too_many(limit)
    return ahead


def too_many(limit: int) -> AttachmentError:
    """El error de una conversación con más documentos de los que admite."""
    return AttachmentError("too_many", f"A conversation admits {limit} documents.")


def advance(
    session: Session,
    message: str,
    attached: Sequence[Document],
    estimation: Estimation,
    learnt: ProjectMetadata | None,
) -> Session:
    """La conversación después de un turno que ha terminado bien.

    Es la transición de estado completa: el turno entra en el historial, los
    documentos se quedan y la memoria pasa a ser la aprendida o, si no se pudo
    aprender (`None`), sigue siendo la de antes.
    """
    return replace(
        session.with_documents(attached),
        history=session.history.appended(remembered(message, attached), estimation.as_written()),
        metadata=learnt or session.metadata,
    )


# ---------------------------------------------------------------------------
# Borde impuro
# ---------------------------------------------------------------------------


def learn(
    metadata: ProjectMetadata, message: str, documents: Sequence[Document], estimation: Estimation
) -> tuple[ProjectMetadata | None, float | None]:
    """Preguntar al modelo qué hechos cambia un turno.

    Devuelve la memoria después del turno, `None` si no se pudo averiguar, y lo
    que ha costado preguntarlo.
    """
    settings = get_settings()
    model = settings.memory_model or settings.llm_model
    system, user = render_prompt(
        PROJECT_FACTS,
        FACTS_VERSION,
        {
            "metadata": metadata,
            "message": message,
            "documents": [document for document in documents if document.text],
            "excerpt": FACTS_EXCERPT,
            "estimation": estimation,
        },
    )
    cost = 0.0
    try:
        completion = llm_wrapper.complete(
            model, system, [{"role": "user", "content": user}],
            max_tokens=FACTS_MAX_TOKENS, temperature=0, response_format=ProjectUpdate,
        )  # fmt: skip
        cost = completion_cost(completion, model)
        record_spend(cost, model=completion.model or model)
        written = ProjectUpdate.model_validate_json(completion.text)
    except (LLMServiceError, ValidationError) as error:
        log.warning("project_facts_failed", error_type=type(error).__name__, error=str(error))
        return None, cost
    change = grounded(written, message, documents)
    if change != written:
        log.info("project_name_discarded", words=len(written.project_name.split()))
    learnt = metadata.updated(change)
    # Los hechos acaban en el system prompt: no merecen más confianza que el cliente.
    if found := injection_in(" ".join(map(str, learnt.model_dump().values()))):
        log.warning("project_facts_refused", fragment=found[:80])
        return None, cost
    log.info(
        "project_facts_updated",
        changed=[name for name, value in learnt if value != getattr(metadata, name)],
    )
    return learnt, cost


def _read_all(uploads: Sequence[Upload], limit: int) -> tuple[list[Document], Counter[str]]:
    """Leer los archivos de un mensaje. Devuelve los documentos y los datos personales ocultados."""
    if len(uploads) > limit:  # antes de leer ninguno
        raise too_many(limit)
    read = [read_attachment(upload) for upload in uploads]
    return [document for document, _ in read], sum((Counter(found) for _, found in read), Counter())


def _turn(
    session_id: str, request: TurnRequest, uploads: Sequence[Upload], version: str
) -> Pipeline:
    """Un turno entero: reservar la conversación, responder, aprender y guardar."""
    limit = get_settings().max_attachments
    with sessions.turn(session_id) as session:
        request, in_message = screen(request)
        attached, in_files = _read_all(uploads, limit)
        ahead = attach(session, attached, limit)
        system, user = render_estimation_prompt(request, version, ahead)
        # El system prompt viaja aparte: el wrapper lo pone el primero para cualquier proveedor.
        _, *history = session.history.to_messages_list(system)
        log.info(
            "generating_turn",
            session_id=session_id,
            turn=session.history.total + 1,
            history_turns=len(session.history),
            documents=len(ahead.documents),
            prompt_version=version,
        )
        result = yield from answer_messages(
            request,
            version,
            system,
            [*history, question(user, [*ahead.documents.values()])],
            dict(Counter(in_message) + in_files),
            by_meaning=ahead.is_blank,
        )
        estimation = result["estimation"]
        learnt, cost = learn(session.metadata, request.description, attached, estimation)
        after = sessions.save(advance(session, request.description, attached, estimation, learnt))
        return result | {
            "cost_usd": total((result["cost_usd"], cost)),
            "session": state_of(after),
            "memory_updated": learnt is not None,
        }


def stream_turn(
    session_id: str,
    request: TurnRequest,
    uploads: Sequence[Upload] = (),
    version: str = DEFAULT_VERSION,
) -> EstimationStream:
    """La estimación de un turno en streaming: como `stream_estimation`, con memoria.

    No ocurre nada hasta que se itera. Entonces, una conversación que no existe o
    que está ocupada se anuncia antes que nada.
    """
    return EstimationStream(_turn(session_id, request, uploads, version))


def estimate_turn(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """El resultado de un `stream_turn` que nadie necesita ver. Mismos argumentos."""
    stream = stream_turn(*args, **kwargs)
    for _ in stream:
        pass
    return stream.result
