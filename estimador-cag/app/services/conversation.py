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
- **Borde impuro**: `learn` pregunta al modelo; `_turn` pone los efectos en orden
  (leer, preguntar, aprender, resumir, guardar) y deja las decisiones al núcleo.

Con `review`, el pipeline pasa a ser el actor de un bucle Actor-Critic-Boss
(`app/services/review.py`). La conversación solo ve el resultado: los borradores
intermedios no entran en el historial ni en la memoria.

Una conversación solo cambia cuando su turno termina bien, porque guardarla es
el último efecto. Tras un error el cliente puede enviar el mismo mensaje otra vez,
con sus archivos, como si nada hubiera pasado.
"""

import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

import structlog

from app.attachments import PDF, AttachmentError, Upload, read_attachment
from app.config import get_settings
from app.guardrails.input import injection_in, screen
from app.prompts.loader import DEFAULT_VERSION, PROJECT_FACTS, render_estimation_prompt
from app.schemas.estimation import AttachmentInfo, SessionState, TurnObservation, TurnRequest
from app.schemas.result import Estimation
from app.services.aside import ask_aside
from app.services.critic import audit
from app.services.llm_service import EstimationStream, Pipeline, answer_messages, total
from app.services.llm_wrapper import Message
from app.services.review import reviewed
from app.services.summary import condense
from app.sessions import Document, ProjectMetadata, ProjectUpdate, Session, sessions
from app.tiers import resolve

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
        audience=session.audience._asdict(),
        documents=[
            AttachmentInfo(
                name=document.name,
                route="upload" if document.file_id else "extract",
                chars=len(document.text),
                truncated=document.truncated,
            )
            for document in session.documents.values()
        ],
        agreements=[anchor.text for anchor in session.history.anchors],
        summary=session.history.summary or None,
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

    Parte de la conversación con la que se preguntó, que ya tiene los documentos y la
    audiencia de este turno. El turno entra en el historial y la memoria pasa a ser la aprendida o, si no se pudo
    aprender (`None`), sigue siendo la de antes.
    """
    return replace(
        session,
        history=session.history.appended(remembered(message, attached), estimation.as_written()),
        metadata=learnt or session.metadata,
    )


def observe(
    after: Session, message: str, result: Mapping[str, Any], cost: float | None, elapsed_ms: int
) -> TurnObservation:
    """Un turno en cifras, a partir de la conversación que deja y del resultado del pipeline.

    `cost` y `elapsed_ms` son los del turno entero, con los hechos y el resumen; los del
    resultado son solo los de la estimación.
    """
    attached = sum(len(document.text) for document in after.documents.values())
    return TurnObservation(
        turn_index=after.history.total,
        session_id=after.session_id,
        enriched_transcript_chars=len(message) + attached,
        attachments_total_chars=attached,
        messages_in_window=2 * len(after.history),
        anchors_count=len(after.history.anchors),
        summary_chars=len(after.history.summary),
        tokens_in=result["input_tokens"],
        tokens_out=result["output_tokens"],
        cost_usd=cost,
        latency_ms=elapsed_ms,
        cache_hit_kind=result["cache"] or "none",
        last_resolved_tier=after.audience.tier,
        attempts=result["attempts"],
        estimation_ms=result["latency_ms"],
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
    written, cost = ask_aside(
        PROJECT_FACTS,
        FACTS_VERSION,
        {
            "metadata": metadata,
            "message": message,
            "documents": [document for document in documents if document.text],
            "excerpt": FACTS_EXCERPT,
            "estimation": estimation,
        },
        ProjectUpdate,
        model=settings.memory_model or settings.llm_model,
        max_tokens=FACTS_MAX_TOKENS,
    )
    if written is None:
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
    limit, t0 = get_settings().max_attachments, time.perf_counter()
    with sessions.turn(session_id) as session:
        request, in_message = screen(request)
        attached, in_files = _read_all(uploads, limit)
        audience = resolve(request.description, session.metadata, session.audience, request.tier)
        ahead = replace(attach(session, attached, limit), audience=audience)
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
            tier=audience.tier,
            tier_rule=audience.rule,
        )
        asked = [*history, question(user, [*ahead.documents.values()])]
        masked = dict(Counter(in_message) + in_files)

        def actor(extra: Sequence[Message] = ()) -> Pipeline:
            """El pipeline de siempre; `extra` le devuelve un borrador con sus defectos."""
            return answer_messages(
                request, version, system, [*asked, *extra], masked,
                by_meaning=ahead.is_blank and not extra,
            )  # fmt: skip

        result = yield from (
            reviewed(request, actor, partial(audit, ahead, request), get_settings().max_review_rounds)
            if request.review
            else actor()
        )
        estimation = result["estimation"]
        learnt, cost = learn(session.metadata, request.description, attached, estimation)
        after = advance(ahead, request.description, attached, estimation, learnt)
        history, summary_cost = condense(after.history)
        after = sessions.save(replace(after, history=history))
        spent = total((result["cost_usd"], cost, summary_cost))
        elapsed = round((time.perf_counter() - t0) * 1000)
        observation = observe(after, request.description, result, spent, elapsed)
        log.info("turn_observed", **observation.model_dump(mode="json"))
        return result | {
            "cost_usd": spent,
            "observation": observation,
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
