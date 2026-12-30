"""Conversaciones: crear una, hablar con ella y ver lo que recuerda."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile, status
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.attachments import AttachmentError, Upload
from app.config import get_settings
from app.problems import CONVERSATION_RESPONSES, PROBLEM_RESPONSES
from app.routers.estimations import DEFAULT_PROMPT, PromptVersion, sse_events
from app.schemas.estimation import (
    DetailLevel,
    OutputFormat,
    ProjectType,
    SessionCreated,
    SessionState,
    Transcript,
    TurnRequest,
    TurnResponse,
    TurnSummary,
)
from app.services.conversation import estimate_turn, state_of, stream_turn
from app.sessions import sessions
from app.tiers import Tier

router = APIRouter(
    prefix="/api/v1/sessions", tags=["sessions"], responses=PROBLEM_RESPONSES | CONVERSATION_RESPONSES
)


def turn_form(
    transcript: Annotated[
        Transcript, Form(description="What the client says: the project, or what changes in it.")
    ],
    project_type: Annotated[ProjectType, Form()] = ProjectType.WEB_SAAS,
    detail_level: Annotated[DetailLevel, Form()] = DetailLevel.MEDIUM,
    output_format: Annotated[OutputFormat, Form()] = OutputFormat.PHASES_TABLE,
    tier: Annotated[
        Tier | None,
        Form(description="Who will read it. Left out, it is worked out from the conversation."),
    ] = None,
    review: Annotated[
        bool, Form(description="Audit the estimation before returning it. Slower and dearer.")
    ] = False,
) -> TurnRequest:
    """Los campos tipados del formulario. Las opciones tienen valor por defecto, así que
    basta con una transcripción."""
    return TurnRequest(
        description=transcript,
        project_type=project_type,
        detail_level=detail_level,
        output_format=output_format,
        tier=tier,
        review=review,
    )


def turn_files(
    attachments: Annotated[
        list[UploadFile] | None, File(description="PDF (.pdf) or Word (.docx) documents.")
    ] = None,
) -> list[Upload]:
    """Los archivos del formulario, en memoria. Uno demasiado grande se rechaza sin leerlo."""
    limit = get_settings().max_attachment_mb
    if large := [f.filename for f in attachments or [] if (f.size or 0) > limit * 1024 * 1024]:
        raise AttachmentError("too_large", f"Over {limit} MB: {', '.join(map(str, large))}.")
    return [Upload(file.filename or "", file.file.read()) for file in attachments or []]


TurnForm = Annotated[TurnRequest, Depends(turn_form)]
TurnFiles = Annotated[list[Upload], Depends(turn_files)]


@router.post("", response_model=SessionCreated, status_code=status.HTTP_201_CREATED)
def create_session() -> SessionCreated:
    """Empezar una conversación. Vive en la memoria del servicio hasta que pasa
    `SESSION_TTL_SECONDS` sin usarse o el servicio se reinicia."""
    return SessionCreated(session_id=sessions.create().session_id)


@router.get("/{session_id}", response_model=SessionState)
def read_session(session_id: str) -> SessionState:
    """Enseñar lo que recuerda una conversación: los hechos del proyecto, sus documentos y
    cuántos turnos siguen viajando al modelo."""
    return state_of(sessions.get(session_id))


@router.post("/{session_id}/estimate", response_model=TurnResponse)
def estimate_in_session(
    session_id: str,
    request: TurnForm,
    files: TurnFiles,
    prompt_version: PromptVersion = DEFAULT_PROMPT,
) -> TurnResponse:
    """Estimar el proyecto de una conversación tras un mensaje más (`multipart/form-data`).

    La respuesta es la de `/estimate` más `session`, la conversación después de este
    turno. Si algo falla, la conversación se queda como estaba.
    """
    return TurnResponse(**estimate_turn(session_id, request, files, prompt_version))


@router.post("/{session_id}/estimate/stream", response_class=EventSourceResponse)
def stream_in_session(
    session_id: str,
    request: TurnForm,
    files: TurnFiles,
    http_request: Request,
    prompt_version: PromptVersion = DEFAULT_PROMPT,
) -> Iterator[ServerSentEvent]:
    """El mismo turno como Server-Sent Events, con los de `/estimate/stream`.

    El texto llega antes de que se extraigan los hechos del proyecto; estos vienen en
    el `session` del evento `done`. Con `review` hay además un evento `review`, con el
    número de ronda (`round`), cada vez que el crítico empieza a leer un borrador.
    """
    yield from sse_events(
        lambda: stream_turn(session_id, request, files, prompt_version),
        http_request.url.path,
        TurnSummary,
    )
