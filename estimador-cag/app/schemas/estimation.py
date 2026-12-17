"""The contract between a client and the service.

A request is a project in the user's words and three bounded choices. The
user describes; the prompt is written by the service, from these fields.
"""

from datetime import date
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from app.schemas.result import Estimation
from app.sessions import ProjectMetadata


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


# Surrounding whitespace is dropped before measuring: twenty spaces describe nothing.
Description = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=20, max_length=2000)
]


Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=120)]
Notes = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class ReferenceProject(BaseModel):
    """A finished project the client or the agency sees as similar to the one to estimate."""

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


# A message of a conversation may be the minutes of a meeting, or just "no payments".
Transcript = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=3, max_length=20_000)
]


class TurnRequest(EstimationRequest):
    """A message of a conversation, with the choices its estimation is written with."""

    description: Transcript = Field(
        description="What the client says now: the project, or what changes in it."
    )


class CallMetrics(BaseModel):
    """What a call to the model reports besides its text."""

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
    """The data of the `done` event: the estimation as data and its metrics."""

    estimation: Estimation
    first_token_ms: int | None = Field(description="Time until the model started writing.")


class AttachmentInfo(BaseModel):
    """What was done with a file."""

    name: str
    route: Literal["extract", "upload"] = Field(
        description="Its text travels in the prompt, or the model reads the file itself."
    )
    chars: int = Field(description="Characters of text read from it.")
    truncated: bool = Field(description="It was longer than MAX_ATTACHMENT_CHARS: the rest is unread.")


class SessionCreated(BaseModel):
    session_id: str = Field(description="Identifies the conversation in every later request.")


class SessionState(SessionCreated):
    """A conversation as the service remembers it."""

    turns: int = Field(description="Messages answered so far.")
    turns_in_history: int = Field(description="Those that still travel to the model.")
    max_turns: int = Field(description="MAX_TURNS: the size of that window.")
    project_metadata: ProjectMetadata = Field(
        description="The facts of the project, which outlive the turns they came from."
    )
    documents: list[AttachmentInfo] = Field(description="The attachments, sent with every turn.")


class TurnOutcome(BaseModel):
    session: SessionState = Field(description="The conversation after this turn.")
    memory_updated: bool = Field(
        description="False when the facts could not be extracted: they stay as they were."
    )


class TurnResponse(EstimationResponse, TurnOutcome):
    """The estimation of a turn. Its cost includes extracting the facts."""


class TurnSummary(StreamSummary, TurnOutcome):
    """The data of the `done` event of a turn."""


class ContextExample(BaseModel):
    title: str
    description: str
    total_hours: int
    total_cost_eur: int


class PromptContext(BaseModel):
    """What a request with these choices sends to the model before the description."""

    provider: str
    model: str
    prompt_version: str
    prompt_versions: list[str] = Field(description="The versions of the prompt the API can render.")
    system_prompt: str = Field(description="The whole system message, examples included.")
    examples: list[ContextExample] = Field(
        description="The past estimations the system message carries as few-shot examples."
    )


class Usage(BaseModel):
    """The day's spend of the service against its daily budget."""

    day: date = Field(description="The UTC day the spend belongs to.")
    spent_usd: float = Field(description="Cost of the calls made so far today.")
    budget_usd: float | None = Field(description="DAILY_BUDGET_USD; null when there is no budget.")
    budget_action: Literal["block", "warn"] = Field(
        description="What happens once the budget is reached: reject the calls or only log."
    )
    remaining_usd: float | None = Field(
        description="What is left of the budget, never below zero; null when there is no budget."
    )
