"""Estimates within a conversation: each turn is answered knowing the ones before it.

A turn is the pipeline of `llm_service` with a longer exchange in front and a
second, smaller question behind: which facts of the project has this changed?
A model answers it because the facts come in the client's own words, in any
order and language, and get corrected later. It can be wrong, so it is kept from
doing harm: it only writes changes, what it writes is checked, and if it fails
the turn goes on with the facts there were.

A conversation changes only when its turn succeeds. After an error the client
can send the same message again, with its files, as if nothing had happened.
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
from app.sessions import Document, ProjectMetadata, ProjectUpdate, Session

log = structlog.get_logger()

FACTS_VERSION, FACTS_MAX_TOKENS = "v1", 800
# Characters of each new document the facts are looked for in: they are stated early.
FACTS_EXCERPT = 8_000
NAME_WORDS = 6


def state_of(session: Session) -> SessionState:
    """A conversation as the API shows it: how much there is, not what was said."""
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


# ---------------------------------------------------------------------------
# What is asked and what is remembered of it
# ---------------------------------------------------------------------------


def _question(text: str, documents: Sequence[Document]) -> Message:
    """The message that is asked, with the files that were uploaded for it.

    The text goes first. Measured with gpt-4o-mini: after the text the file is
    used; before it, its tokens are charged all the same and its content ignored.
    """
    files = [
        {"type": "file", "file": {"file_id": document.file_id, "format": PDF}}
        for document in documents
        if document.file_id
    ]
    return {"role": "user", "content": [{"type": "text", "text": text}, *files] if files else text}


def _remembered(message: str, documents: Sequence[Document]) -> str:
    """A message as later turns see it: its documents are named, not repeated."""
    names = ", ".join(document.name for document in documents)
    return f"{message}\n\n(Attached: {names})" if names else message


def _grounded(
    change: ProjectUpdate, message: str, documents: Sequence[Document]
) -> ProjectUpdate:
    """The change without a name nobody gave.

    Models like to baptise a project with its description, and a wrong name would
    title every estimation from then on. A real one is short and somebody wrote it.
    """
    if not (name := change.project_name):
        return change

    def flat(text: str) -> str:
        return " ".join(text.split()).casefold()

    said = flat(name) in flat(" ".join([message, *(d.text for d in documents)]))
    unread = any(not document.text for document in documents)  # a scan only the model has seen
    if (said or unread) and len(name.split()) <= NAME_WORDS:
        return change
    log.info("project_name_discarded", words=len(name.split()), said=said)
    return change.model_copy(update={"project_name": None})


def learn(
    metadata: ProjectMetadata, message: str, documents: Sequence[Document], estimation: Estimation
) -> tuple[ProjectMetadata | None, float | None]:
    """The memory after a turn, None if it could not be worked out, and what it cost."""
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
        change = ProjectUpdate.model_validate_json(completion.text)
    except (LLMServiceError, ValidationError) as error:
        log.warning("project_facts_failed", error_type=type(error).__name__, error=str(error))
        return None, cost
    learnt = metadata.updated(_grounded(change, message, documents))
    # The facts end up in the system prompt, so they get no more trust than the client.
    if found := injection_in(" ".join(map(str, learnt.model_dump().values()))):
        log.warning("project_facts_refused", fragment=found[:80])
        return None, cost
    log.info(
        "project_facts_updated",
        changed=[name for name, value in learnt if value != getattr(metadata, name)],
    )
    return learnt, cost


# ---------------------------------------------------------------------------
# The turn
# ---------------------------------------------------------------------------


def _with_attachments(
    session: Session, uploads: Sequence[Upload]
) -> tuple[Session, list[Document], Counter[str]]:
    """The conversation as it will be with some new files, without touching the one there is."""
    limit = get_settings().max_attachments
    too_many = AttachmentError("too_many", f"A conversation admits {limit} documents.")
    if len(uploads) > limit:  # before reading any of them
        raise too_many
    read = [read_attachment(upload) for upload in uploads]
    attached = [document for document, _ in read]
    documents = session.documents | {document.name: document for document in attached}
    if len(documents) > limit:
        raise too_many
    masked = sum((Counter(found) for _, found in read), Counter())
    return replace(session, documents=documents), attached, masked


def _turn(
    session: Session, request: TurnRequest, uploads: Sequence[Upload], version: str
) -> Pipeline:
    with session.turn():
        request, in_message = screen(request)
        ahead, attached, in_files = _with_attachments(session, uploads)
        system, user = render_estimation_prompt(request, version, ahead)
        # The system prompt travels on its own: the wrapper puts it first for any provider.
        _, *history = session.history.to_messages_list(system)
        log.info(
            "generating_turn",
            session_id=session.session_id,
            turn=session.history.total + 1,
            history_turns=len(session.history),
            documents=len(ahead.documents),
            prompt_version=version,
        )
        result = yield from answer_messages(
            request,
            version,
            system,
            [*history, _question(user, [*ahead.documents.values()])],
            dict(Counter(in_message) + in_files),
            by_meaning=ahead.is_blank,
        )
        estimation = result["estimation"]
        learnt, cost = learn(session.metadata, request.description, attached, estimation)

        session.documents = ahead.documents
        session.history.append(_remembered(request.description, attached), estimation.as_written())
        session.metadata = learnt or session.metadata
        return result | {
            "cost_usd": total((result["cost_usd"], cost)),
            "session": state_of(session),
            "memory_updated": learnt is not None,
        }


def stream_turn(
    session: Session,
    request: TurnRequest,
    uploads: Sequence[Upload] = (),
    version: str = DEFAULT_VERSION,
) -> EstimationStream:
    """Stream the estimation of a turn: like `stream_estimation`, with a memory."""
    return EstimationStream(_turn(session, request, uploads, version))


def estimate_turn(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """The result of a `stream_turn` nobody needs to watch. Same arguments."""
    stream = stream_turn(*args, **kwargs)
    for _ in stream:
        pass
    return stream.result
