"""What the service remembers of a conversation.

Three things, kept apart because they age differently:

- **History**: the last turns, word for word. It is what travels in `messages`,
  so it is bounded: past `MAX_TURNS` the oldest turn is forgotten.
- **Memory** (`ProjectMetadata`): the facts of the project in hand. It is small,
  it is rewritten after every turn and it outlives the turns it came from.
- **Documents**: the text of the attachments. Inside a turn they would travel
  once per turn in the window and then be lost; here they travel once, always.

Everything lives in a dictionary of this process, on purpose: in this phase a
conversation is a working session, losing it costs a few messages, and there is
no second process to share it with. The price is that a restart forgets every
conversation and that the API must run with one worker. `SessionStore` is the
only place that would change to keep them in Redis or in a database.
"""

import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from typing import NamedTuple
from uuid import uuid4

import structlog
from pydantic import BaseModel, Field

from app.config import get_settings
from app.services.llm_wrapper import Message

log = structlog.get_logger()

NAME_LIMIT, SCOPE_LIMIT = 120, 2000


class SessionNotFoundError(LookupError):
    """No live conversation has that identifier."""

    def __init__(self, session_id: str) -> None:
        super().__init__(
            f"There is no conversation '{session_id}': it expired, the service restarted "
            "or it never existed. Start another one."
        )


class SessionBusyError(Exception):
    """The previous message of the conversation is still being answered."""

    def __init__(self) -> None:
        super().__init__("The previous message of this conversation is still being answered.")


# ---------------------------------------------------------------------------
# Memory: what is known about the project
# ---------------------------------------------------------------------------


class ProjectUpdate(BaseModel):
    """What one turn changes in the memory; it is what the extractor writes.

    Changes and not a new state: a fact the model forgets to repeat is not lost,
    and one that stops being true can be taken out.
    """

    project_name: str | None = Field(
        description="Name the client gave the project in this turn. Null if they gave none."
    )
    assumed_team_size: int | None = Field(
        description="People in the team, as stated by the client or by the estimation. Null if unknown."
    )
    technologies_added: list[str] = Field(
        description="Technologies, products and platforms this turn brings in."
    )
    technologies_dropped: list[str] = Field(
        description="Technologies already known that this turn discards or replaces."
    )
    agreed_scope: str | None = Field(
        description="The whole scope after this turn, in one paragraph. Null if it did not change."
    )


class ProjectMetadata(BaseModel):
    """The facts of the project in hand. Empty until the first turn is over."""

    project_name: str | None = Field(default=None, description="As the client calls it.")
    assumed_team_size: int | None = Field(default=None, description="People in the team.")
    mentioned_technologies: list[str] = Field(default_factory=list)
    agreed_scope: str | None = Field(default=None, description="What is in, and what is out.")

    @property
    def is_empty(self) -> bool:
        return self == ProjectMetadata()

    def updated(self, change: ProjectUpdate) -> ProjectMetadata:
        """This memory after a turn. What the turn says nothing about stays as it was."""
        out = {name.strip().casefold() for name in change.technologies_dropped}
        # By its lower case, so "postgres" does not join "Postgres"; the first spelling stays.
        kept: dict[str, str] = {}
        for name in map(str.strip, self.mentioned_technologies + change.technologies_added):
            if name and name.casefold() not in out:
                kept.setdefault(name.casefold(), name)
        size = change.assumed_team_size
        return ProjectMetadata(
            project_name=(change.project_name or "").strip()[:NAME_LIMIT] or self.project_name,
            assumed_team_size=size if size and size > 0 else self.assumed_team_size,
            mentioned_technologies=list(kept.values()),
            agreed_scope=(change.agreed_scope or "").strip()[:SCOPE_LIMIT] or self.agreed_scope,
        )


# ---------------------------------------------------------------------------
# History: the last turns
# ---------------------------------------------------------------------------


class Turn(NamedTuple):
    user: str
    assistant: str


class ConversationHistory:
    """The last `max_turns` turns, a turn being what the client said and the answer."""

    def __init__(self, max_turns: int) -> None:
        # Whole turns, so the window can never start with an answer to nothing.
        self._turns: deque[Turn] = deque(maxlen=max_turns)
        self.total = 0  # turns so far, forgotten ones included

    def __len__(self) -> int:
        return len(self._turns)

    @property
    def max_turns(self) -> int:
        return self._turns.maxlen

    def append(self, user: str, assistant: str) -> None:
        self._turns.append(Turn(user, assistant))
        self.total += 1

    def to_messages_list(self, system: str) -> list[Message]:
        """The `messages` of the next call, up to the new question.

        The system prompt is not part of the window: it is written again for
        each call, from the memory of that moment, so it can never be the one
        that gets discarded.
        """
        return [
            {"role": "system", "content": system},
            *(
                {"role": role, "content": content}
                for turn in self._turns
                for role, content in turn._asdict().items()
            ),
        ]


# ---------------------------------------------------------------------------
# The conversation
# ---------------------------------------------------------------------------


class Document(NamedTuple):
    """An attachment, ready to be sent to a model."""

    name: str
    text: str  # without personal data; empty for a scan
    truncated: bool = False
    file_id: str | None = None  # in the Files API of the provider, if it was uploaded


@dataclass
class Session:
    """One conversation about one project."""

    history: ConversationHistory
    metadata: ProjectMetadata = field(default_factory=ProjectMetadata)
    documents: dict[str, Document] = field(default_factory=dict)  # by name: the last version wins
    session_id: str = field(default_factory=lambda: str(uuid4()))
    used_at: float = 0.0
    _lock: Lock = field(default_factory=Lock, repr=False)

    @property
    def is_blank(self) -> bool:
        """Nothing in it can change an answer yet."""
        return not self.history.total and not self.documents and self.metadata.is_empty

    @contextmanager
    def turn(self) -> Iterator[None]:
        """Hold the conversation while one message is answered: two at once would
        each be answered without the other."""
        if not self._lock.acquire(blocking=False):
            raise SessionBusyError
        try:
            yield
        finally:
            self._lock.release()


class SessionStore:
    """The live conversations of this process. One nobody uses for
    `SESSION_TTL_SECONDS` is dropped, so the dictionary does not grow for ever."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock, self._lock = clock, Lock()
        self._sessions: dict[str, Session] = {}

    def __len__(self) -> int:
        return len(self._sessions)

    def _drop_expired(self) -> None:
        oldest = self._clock() - get_settings().session_ttl_seconds
        self._sessions = {key: s for key, s in self._sessions.items() if s.used_at > oldest}

    def create(self) -> Session:
        session = Session(ConversationHistory(get_settings().max_turns), used_at=self._clock())
        with self._lock:
            self._drop_expired()
            self._sessions[session.session_id] = session
        log.info("session_created", session_id=session.session_id, live_sessions=len(self))
        return session

    def get(self, session_id: str) -> Session:
        with self._lock:
            self._drop_expired()
            if (session := self._sessions.get(session_id)) is None:
                raise SessionNotFoundError(session_id)
            session.used_at = self._clock()
            return session


sessions = SessionStore()
