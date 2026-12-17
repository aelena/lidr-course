"""Conversations: create one, talk to it, look at what it remembers."""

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
) -> TurnRequest:
    """The typed fields of the form. The choices have defaults, so a transcript is enough."""
    return TurnRequest(
        description=transcript,
        project_type=project_type,
        detail_level=detail_level,
        output_format=output_format,
    )


def turn_files(
    attachments: Annotated[
        list[UploadFile] | None, File(description="PDF (.pdf) or Word (.docx) documents.")
    ] = None,
) -> list[Upload]:
    """The files of the form, in memory. One that is too large is refused before it is read."""
    limit = get_settings().max_attachment_mb
    if large := [f.filename for f in attachments or [] if (f.size or 0) > limit * 1024 * 1024]:
        raise AttachmentError("too_large", f"Over {limit} MB: {', '.join(map(str, large))}.")
    return [Upload(file.filename or "", file.file.read()) for file in attachments or []]


TurnForm = Annotated[TurnRequest, Depends(turn_form)]
TurnFiles = Annotated[list[Upload], Depends(turn_files)]


@router.post("", response_model=SessionCreated, status_code=status.HTTP_201_CREATED)
def create_session() -> SessionCreated:
    """Start a conversation. It lives in the memory of the service, until it is left
    idle for `SESSION_TTL_SECONDS` or the service restarts."""
    return SessionCreated(session_id=sessions.create().session_id)


@router.get("/{session_id}", response_model=SessionState)
def read_session(session_id: str) -> SessionState:
    """Show what a conversation remembers: the facts of the project, its documents and
    how many turns still travel to the model."""
    return state_of(sessions.get(session_id))


@router.post("/{session_id}/estimate", response_model=TurnResponse)
def estimate_in_session(
    session_id: str,
    request: TurnForm,
    files: TurnFiles,
    prompt_version: PromptVersion = DEFAULT_PROMPT,
) -> TurnResponse:
    """Estimate the project of a conversation after one more message (`multipart/form-data`).

    The answer is the one of `/estimate` plus `session`, the conversation after
    this turn. If anything fails, the conversation stays as it was.
    """
    return TurnResponse(**estimate_turn(sessions.get(session_id), request, files, prompt_version))


@router.post("/{session_id}/estimate/stream", response_class=EventSourceResponse)
def stream_in_session(
    session_id: str,
    request: TurnForm,
    files: TurnFiles,
    http_request: Request,
    prompt_version: PromptVersion = DEFAULT_PROMPT,
) -> Iterator[ServerSentEvent]:
    """The same turn as Server-Sent Events, with those of `/estimate/stream`.

    The text arrives before the facts of the project are extracted; they come in
    the `session` of the `done` event.
    """
    yield from sse_events(
        lambda: stream_turn(sessions.get(session_id), request, files, prompt_version),
        http_request.url.path,
        TurnSummary,
    )
