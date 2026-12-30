"""El contrato entre un cliente y el servicio.

Una petición es un proyecto con las palabras del usuario y tres opciones cerradas.
El usuario describe; el prompt lo escribe el servicio a partir de estos campos.
"""

from datetime import date
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from app.schemas.result import Estimation
from app.schemas.review import ReviewTrace
from app.sessions import ProjectMetadata
from app.tiers import Tier


class ProjectType(StrEnum):
    MOBILE_APP = "mobile_app"
    WEB_SAAS = "web_saas"
    INTERNAL_TOOL = "internal_tool"
    DATA_PIPELINE = "data_pipeline"


class DetailLevel(StrEnum):
    SUMMARY = "summary"
    MEDIUM = "medium"
    DETAILED = "detailed"


class OutputFormat(StrEnum):
    PHASES_TABLE = "phases_table"
    LINE_ITEMS = "line_items"
    NARRATIVE = "narrative"


# Los espacios de los extremos se quitan antes de medir: veinte espacios no describen nada.
Description = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=20, max_length=2000)
]


Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=120)]
Notes = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class ReferenceProject(BaseModel):
    """Un proyecto terminado que el cliente o la agencia ven parecido al que se estima."""

    name: Name
    hours: int = Field(gt=0, description="Hours it took.")
    cost_eur: int = Field(gt=0, description="What it cost, in EUR and excluding VAT.")
    notes: Notes | None = Field(default=None, description="What makes it comparable, or not.")


class EstimationRequest(BaseModel):
    description: Description = Field(description="The project to estimate, in the user's words.")
    project_type: ProjectType = Field(description="The kind of project.")
    detail_level: DetailLevel = Field(description="How deep the estimation goes.")
    output_format: OutputFormat = Field(description="The layout of the estimation.")
    reference_projects: list[ReferenceProject] | None = Field(
        default=None,
        max_length=5,
        description="Similar projects to calibrate against, on top of the prompt's own examples.",
    )


# Un mensaje de una conversación puede ser el acta de una reunión o solo "sin pagos".
Transcript = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=3, max_length=20_000)
]


class TurnRequest(EstimationRequest):
    """Un mensaje de una conversación, con las opciones con las que se escribe su estimación."""

    description: Transcript = Field(
        description="What the client says now: the project, or what changes in it."
    )
    tier: Tier | None = Field(
        default=None,
        description="Who will read the estimation. Null: it is worked out from the conversation.",
    )
    review: bool = Field(
        default=False,
        description="Have an independent critic audit the estimation, and rewrite it if needed.",
    )


class CallMetrics(BaseModel):
    """Lo que se informa de una llamada al modelo además de su texto."""

    prompt_version: str = Field(description="Version of the prompt that produced the estimation.")
    model: str = Field(description="The model that answered: the fallback, if it stepped in.")
    provider: str
    finish_reason: str = Field(description="Why the model stopped generating.")
    attempts: int = Field(
        description=(
            "Times the model was asked: one, plus one per correction, and 0 from the cache. "
            "The tokens and the cost add them all up."
        )
    )
    input_tokens: int
    output_tokens: int
    latency_ms: int = Field(description="Time spent calling the model.")
    cost_usd: float | None = Field(
        default=None,
        description=(
            "Cost of the request in USD, from its tokens and the price table; "
            "null when the model is not in the table."
        ),
    )
    cache_hit: bool = Field(
        default=False,
        description=(
            "The estimation was served from the cache: the model did not write one, so "
            "the request has no tokens."
        ),
    )
    cache: Literal["exact", "semantic"] | None = Field(
        default=None,
        description=(
            "How it was found: the same request, which costs nothing, or another wording of "
            "the same project, which costs what it took to recognise it."
        ),
    )
    similarity: float | None = Field(
        default=None, description="Of both descriptions, from 0 to 1; only for a semantic hit."
    )
    masked: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Personal data found in the request and masked before the model saw it: "
            "how much of each kind (`email`, `phone`, `iban`, `card`, `id`)."
        ),
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="What the estimation still does not meet after asking the model to correct it.",
    )


class EstimationResponse(CallMetrics):
    text: str = Field(description="The estimation in Markdown, in the requested layout.")
    estimation: Estimation = Field(description="The same estimation as data.")


class StreamSummary(CallMetrics):
    """Los datos del evento `done`: la estimación como datos y sus métricas."""

    estimation: Estimation
    first_token_ms: int | None = Field(description="Time until the model started writing.")


class AttachmentInfo(BaseModel):
    """Lo que se hizo con un archivo."""

    name: str
    route: Literal["extract", "upload"] = Field(
        description="Its text travels in the prompt, or the model reads the file itself."
    )
    chars: int = Field(description="Characters of text read from it.")
    truncated: bool = Field(description="It was longer than MAX_ATTACHMENT_CHARS: the rest is unread.")


class SessionCreated(BaseModel):
    session_id: str = Field(description="Identifies the conversation in every later request.")


class AudienceInfo(BaseModel):
    """Para quién se escribió la última estimación y por qué."""

    tier: Tier
    rule: str = Field(
        description=(
            "What decided it: `explicit` (the request asked for it), the name of a rule, "
            "`inherited` (the previous turn) or `default`."
        )
    )


class SessionState(SessionCreated):
    """Una conversación tal como la recuerda el servicio."""

    turns: int = Field(description="Messages answered so far.")
    turns_in_history: int = Field(description="Those that still travel to the model.")
    max_turns: int = Field(description="MAX_TURNS: the size of that window.")
    project_metadata: ProjectMetadata = Field(
        description="The facts of the project, which outlive the turns they came from."
    )
    audience: AudienceInfo
    documents: list[AttachmentInfo] = Field(description="The attachments, sent with every turn.")
    agreements: list[str] = Field(
        description=(
            "Sentences of the client kept word for word after their turn left the window: "
            "signed contracts, closed budgets, regulations."
        )
    )
    summary: str | None = Field(
        description="What is left of the other turns that no longer travel. Null until one leaves."
    )


class TurnObservation(BaseModel):
    """Un turno en cifras: lo que se envió, lo que costó y lo que queda en la memoria.

    Es el contenido del evento `turn_observed`. Junta en una fila lo que el log reparte
    entre varios eventos, así que comparar dos magnitudes de un turno no obliga a casarlos.
    """

    turn_index: int = Field(description="Which turn of the conversation it is, from 1.")
    session_id: str
    enriched_transcript_chars: int = Field(
        description="Characters of the message plus the text of the documents sent with it."
    )
    attachments_total_chars: int = Field(
        description="Characters of the documents alone. All of the conversation: they travel every turn."
    )
    messages_in_window: int = Field(description="Messages the next turn will carry, two per turn.")
    anchors_count: int
    summary_chars: int
    tokens_in: int = Field(description="Of the estimation, adding up its attempts.")
    tokens_out: int
    cost_usd: float | None = Field(
        description="Of the whole turn: estimation, facts and summary. Null if a price is unknown."
    )
    latency_ms: int = Field(description="Of the whole turn, which is what the client waits.")
    cache_hit_kind: Literal["none", "exact", "semantic"]
    last_resolved_tier: Tier
    attempts: int = Field(description="Times the model was asked for the estimation; 0 from a cache.")
    estimation_ms: int = Field(description="The part of the latency spent on the estimation.")


class TurnOutcome(BaseModel):
    session: SessionState = Field(description="The conversation after this turn.")
    memory_updated: bool = Field(
        description="False when the facts could not be extracted: they stay as they were."
    )
    review: ReviewTrace | None = Field(
        default=None, description="What the critic found in each round. Null without a review."
    )
    observation: TurnObservation = Field(description="The turn in figures, as logged.")


class TurnResponse(EstimationResponse, TurnOutcome):
    """La estimación de un turno. Su coste incluye extraer los hechos."""


class TurnSummary(StreamSummary, TurnOutcome):
    """Los datos del evento `done` de un turno."""


class ContextExample(BaseModel):
    title: str
    description: str
    total_hours: int
    total_cost_eur: int


class PromptContext(BaseModel):
    """Lo que una petición con estas opciones envía al modelo antes de la descripción."""

    provider: str
    model: str
    prompt_version: str
    prompt_versions: list[str] = Field(description="The versions of the prompt the API can render.")
    system_prompt: str = Field(description="The whole system message, examples included.")
    examples: list[ContextExample] = Field(
        description="The past estimations the system message carries as few-shot examples."
    )


class Usage(BaseModel):
    """El gasto del día del servicio frente a su presupuesto diario."""

    day: date = Field(description="The UTC day the spend belongs to.")
    spent_usd: float = Field(description="Cost of the calls made so far today.")
    budget_usd: float | None = Field(description="DAILY_BUDGET_USD; null when there is no budget.")
    budget_action: Literal["block", "warn"] = Field(
        description="What happens once the budget is reached: reject the calls or only log."
    )
    remaining_usd: float | None = Field(
        description="What is left of the budget, never below zero; null when there is no budget."
    )
