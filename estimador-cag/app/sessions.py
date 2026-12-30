"""Lo que el servicio recuerda de una conversación.

Son tres cosas, separadas porque envejecen de forma distinta:

- **Historial** (`ConversationHistory`): los últimos turnos, palabra por palabra.
  Es lo que viaja en `messages`, así que está acotado: al pasar de `MAX_TURNS` sale
  el turno más antiguo. De él quedan sus compromisos, literales (`app/anchors.py`),
  y un resumen acumulado de lo demás (`app/services/summary.py`).
- **Memoria** (`ProjectMetadata`): los hechos del proyecto en curso. Es pequeña,
  se reescribe tras cada turno y sobrevive a los turnos de los que salió.
- **Documentos**: el texto de los adjuntos. Dentro de un turno viajarían una vez
  por cada turno de la ventana y después se perderían; aquí viajan una vez, siempre.

El módulo sigue el patrón puro/impuro:

- **Núcleo puro.** El estado es inmutable. Un turno no modifica una `Session`:
  produce otra. Las transiciones (`appended`, `updated`, `with_documents`) son
  funciones de sus argumentos y se prueban sin dobles.
- **Borde impuro.** `SessionStore` es el único sitio con estado mutable, reloj,
  cerrojo y log: entrega una foto de la conversación y guarda la siguiente.

Todo vive en un diccionario de este proceso, a propósito: en esta fase una
conversación es una sesión de trabajo, perderla cuesta unos pocos mensajes y no
hay un segundo proceso con el que compartirla. El precio es que un reinicio olvida
todas las conversaciones y que la API tiene que ejecutarse con un solo worker.
Para guardarlas en Redis o en una base de datos solo habría que cambiar
`SessionStore`.
"""

import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from threading import Lock
from typing import NamedTuple, Self
from uuid import uuid4

import structlog
from pydantic import BaseModel, ConfigDict, Field

from app.anchors import Anchor, anchored
from app.config import get_settings
from app.services.llm_wrapper import Message
from app.tiers import Audience

log = structlog.get_logger()

NAME_LIMIT, SCOPE_LIMIT, SUMMARY_LIMIT = 120, 2000, 2500
MAX_PENDING = 6  # turnos que esperan a que se los pueda resumir


class SessionNotFoundError(LookupError):
    """Ninguna conversación viva tiene ese identificador."""

    def __init__(self, session_id: str) -> None:
        super().__init__(
            f"There is no conversation '{session_id}': it expired, the service restarted "
            "or it never existed. Start another one."
        )


class SessionBusyError(Exception):
    """Todavía se está respondiendo al mensaje anterior de la conversación."""

    def __init__(self) -> None:
        super().__init__("The previous message of this conversation is still being answered.")


# ---------------------------------------------------------------------------
# Núcleo puro · Memoria: lo que se sabe del proyecto
# ---------------------------------------------------------------------------


class ProjectUpdate(BaseModel):
    """Lo que un turno cambia en la memoria; es lo que escribe el extractor.

    Son cambios y no un estado nuevo: un hecho que el modelo olvide repetir no se
    pierde, y uno que deja de ser cierto se puede quitar.
    """

    # La descripción del schema la lee el modelo: es parte del prompt, no documentación.
    model_config = ConfigDict(
        json_schema_extra={
            "description": "What one turn changes in the memory; it is what the extractor writes.\n\n"
            "Changes and not a new state: a fact the model forgets to repeat is not lost,\n"
            "and one that stops being true can be taken out."
        }
    )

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
    """Los hechos del proyecto en curso. Está vacía hasta que termina el primer turno."""

    project_name: str | None = Field(default=None, description="As the client calls it.")
    assumed_team_size: int | None = Field(default=None, description="People in the team.")
    mentioned_technologies: list[str] = Field(default_factory=list)
    agreed_scope: str | None = Field(default=None, description="What is in, and what is out.")

    @property
    def is_empty(self) -> bool:
        """Si todavía no se sabe nada del proyecto."""
        return self == ProjectMetadata()

    def updated(self, change: ProjectUpdate) -> ProjectMetadata:
        """La memoria después de un turno. Lo que el turno no menciona se queda como estaba.

        Es pura: devuelve otra memoria y no toca esta. También es la última barrera
        ante el extractor: ignora nombres en blanco y equipos imposibles, no repite
        una tecnología por sus mayúsculas y recorta lo que no cabría en el prompt.
        """
        out = {name.strip().casefold() for name in change.technologies_dropped}
        # Por sus minúsculas: "postgres" no se suma a "Postgres" y queda la primera grafía.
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
# Núcleo puro · Historial: los últimos turnos
# ---------------------------------------------------------------------------


class Turn(NamedTuple):
    """Un turno: lo que dijo el cliente y la respuesta que recibió."""

    user: str
    assistant: str


@dataclass(frozen=True)
class ConversationHistory:
    """Los últimos `max_turns` turnos de una conversación, y lo que queda de los anteriores.

    Guarda turnos enteros y no mensajes sueltos, así que la ventana nunca puede
    empezar con una respuesta a una pregunta que ya no está.

    Un turno que sale de la ventana deja dos cosas. Sus anclas se recogen aquí mismo,
    sin preguntar a nadie, y no se pierden aunque falle todo lo demás. El resto espera
    en `pending` a que un modelo lo resuma: es un efecto, así que ocurre fuera.
    """

    max_turns: int
    turns: tuple[Turn, ...] = ()
    total: int = 0  # turnos hasta ahora, incluidos los olvidados
    anchors: tuple[Anchor, ...] = ()
    summary: str = ""
    pending: tuple[Turn, ...] = ()  # fuera de la ventana y todavía sin resumir

    def __len__(self) -> int:
        return len(self.turns)

    def appended(self, user: str, assistant: str) -> Self:
        """El historial con un turno más; si no cabe, el más antiguo sale de la ventana.

        Los turnos pendientes también están acotados: si el resumen falla una y otra
        vez, se olvidan los más antiguos en lugar de crecer sin fin.
        """
        turns = (*self.turns, Turn(user, assistant))
        gone, kept = turns[: -self.max_turns], turns[-self.max_turns :]
        return replace(
            self,
            turns=kept,
            total=self.total + 1,
            anchors=anchored(self.anchors, (turn.user for turn in gone)),
            pending=(*self.pending, *gone)[-MAX_PENDING:],
        )

    def summarised(self, summary: str) -> Self:
        """El historial con un resumen nuevo, que ya incluye los turnos pendientes."""
        return replace(self, summary=summary[:SUMMARY_LIMIT], pending=())

    def to_messages_list(self, system: str) -> list[Message]:
        """Los `messages` de la próxima llamada, hasta la nueva pregunta.

        El system prompt no forma parte de la ventana: se vuelve a escribir en
        cada llamada a partir de la memoria de ese momento, así que nunca puede
        ser lo que se descarta.
        """
        return [
            {"role": "system", "content": system},
            *(
                {"role": role, "content": content}
                for turn in self.turns
                for role, content in turn._asdict().items()
            ),
        ]


# ---------------------------------------------------------------------------
# Núcleo puro · La conversación
# ---------------------------------------------------------------------------


class Document(NamedTuple):
    """Un adjunto, listo para enviarse a un modelo."""

    name: str
    text: str  # sin datos personales; vacío si es un escaneado
    truncated: bool = False
    file_id: str | None = None  # en la Files API del proveedor, si se subió


@dataclass(frozen=True)
class Session:
    """Una conversación sobre un proyecto, tal como está entre dos turnos."""

    history: ConversationHistory
    metadata: ProjectMetadata = field(default_factory=ProjectMetadata)
    documents: Mapping[str, Document] = field(default_factory=dict)  # por nombre
    session_id: str = field(default_factory=lambda: str(uuid4()))
    audience: Audience = Audience()  # para quién se escribió la última estimación

    @property
    def is_blank(self) -> bool:
        """Si todavía no hay en ella nada que pueda cambiar una respuesta."""
        return not self.history.total and not self.documents and self.metadata.is_empty

    def with_documents(self, documents: Iterable[Document]) -> Self:
        """La conversación con más documentos; de dos con el mismo nombre queda el último."""
        return replace(self, documents={**self.documents, **{d.name: d for d in documents}})


# ---------------------------------------------------------------------------
# Borde impuro · Las conversaciones vivas
# ---------------------------------------------------------------------------


class Kept(NamedTuple):
    """Una conversación guardada y la última vez que se usó."""

    session: Session
    used_at: float


class SessionStore:
    """Las conversaciones vivas de este proceso, y el único estado que cambia.

    Quien la usa recibe valores inmutables: `get` da una foto, `turn` la reserva
    mientras se responde un mensaje y `save` pone la siguiente en su lugar. La que
    nadie usa durante `SESSION_TTL_SECONDS` se descarta, para que el diccionario no
    crezca sin fin.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock, self._lock = clock, Lock()
        self._kept: dict[str, Kept] = {}
        self._busy: set[str] = set()

    def __len__(self) -> int:
        return len(self._kept)

    def clear(self) -> None:
        """Olvidarlo todo, como hace un reinicio."""
        with self._lock:
            self._kept = {}

    def _put(self, session: Session) -> Session:
        """Guardar una conversación como recién usada y soltar las caducadas."""
        now = self._clock()
        oldest = now - get_settings().session_ttl_seconds
        self._kept = {key: kept for key, kept in self._kept.items() if kept.used_at > oldest}
        self._kept[session.session_id] = Kept(session, now)
        return session

    def _take(self, session_id: str) -> Session:
        kept = self._kept.get(session_id)
        if kept is None or kept.used_at <= self._clock() - get_settings().session_ttl_seconds:
            raise SessionNotFoundError(session_id)
        return self._put(kept.session)

    def create(self) -> Session:
        """Empezar una conversación vacía."""
        with self._lock:
            session = self._put(Session(ConversationHistory(get_settings().max_turns)))
        log.info("session_created", session_id=session.session_id, live_sessions=len(self))
        return session

    def get(self, session_id: str) -> Session:
        """La conversación tal como está ahora; `SessionNotFoundError` si ya no vive."""
        with self._lock:
            return self._take(session_id)

    def save(self, session: Session) -> Session:
        """Poner una conversación en el lugar de la que tenía su identificador."""
        with self._lock:
            return self._put(session)

    @contextmanager
    def turn(self, session_id: str) -> Iterator[Session]:
        """Reservar una conversación mientras se responde un mensaje.

        Dos mensajes a la vez se responderían cada uno sin saber del otro, así
        que el segundo recibe `SessionBusyError`. Si el turno falla no hay nada que
        deshacer: solo cambia la conversación quien llama a `save`.
        """
        with self._lock:
            session = self._take(session_id)
            if session_id in self._busy:
                raise SessionBusyError
            self._busy.add(session_id)
        try:
            yield session
        finally:
            with self._lock:
                self._busy.discard(session_id)


sessions = SessionStore()
