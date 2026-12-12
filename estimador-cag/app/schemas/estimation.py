from datetime import date
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator

from app.context.examples import ExampleFormat
from app.services.llm_service import (
    DEFAULT_MAX_TOKENS,
    PreprocessingMode,
    ReasoningEffort,
)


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


class EstimationRequest(BaseModel):
    """What a client asks for: a project in the user's words and three bounded choices.

    The user describes; the prompt is written by the service, from these fields.
    """

    description: Description = Field(description="The project to estimate, in the user's words.")
    project_type: ProjectType = Field(description="The kind of project.")
    detail_level: DetailLevel = Field(description="How deep the estimation goes.")
    output_format: OutputFormat = Field(description="The layout of the estimation.")


class TranscriptionRequest(BaseModel):
    transcription: str = Field(
        min_length=1, description="Transcription of the meeting with the client."
    )
    preprocessing: PreprocessingMode = Field(
        default="none",
        description=(
            "How a noisy transcription is handled: 'none' sends it as is, "
            "'inline_cleaning' adds cleaning instructions to the system prompt, "
            "'two_phase' makes a first LLM call that turns it into a requirements list."
        ),
    )
    example_format: ExampleFormat = Field(
        default="markdown",
        description="How the past estimations are written in the prompt.",
    )
    num_examples: int = Field(
        default=3, ge=0, description="Maximum number of past estimations to inject."
    )
    use_examples: bool = Field(
        default=True,
        description="Inject past estimations. Set to false to compare against no context.",
    )
    model: str | None = Field(
        default=None,
        description=(
            "Model to use instead of LLM_MODEL, as LiteLLM names it: 'gpt-4o', "
            "'anthropic/claude-haiku-4-5'. A model chosen here has no fallback."
        ),
    )
    max_tokens: int = Field(
        default=DEFAULT_MAX_TOKENS,
        ge=1,
        description="Maximum tokens the model may generate.",
    )
    reasoning_effort: ReasoningEffort | None = Field(
        default=None,
        description=(
            "How hard a reasoning model thinks before answering. A model that does "
            "not reason ignores it."
        ),
    )
    evaluate: bool = Field(
        default=False,
        description="Include a structural validation of the estimation in the response.",
    )

    @field_validator("transcription")
    @classmethod
    def transcription_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("transcription must not be blank")
        return value


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class StreamEstimationRequest(TranscriptionRequest):
    history: list[ConversationTurn] = Field(
        default_factory=list,
        description=(
            "Earlier turns of the conversation, oldest first, so a client can "
            "follow up on an estimation. Empty for a first transcription."
        ),
    )


class ContextExample(BaseModel):
    title: str
    meeting_summary: str
    estimation: str = Field(description="The past estimation as it is written in the prompt.")
    total_hours: int
    total_cost_eur: int


class PromptContext(BaseModel):
    """What every call sends to the model before the conversation."""

    provider: str
    model: str
    system_prompt: str = Field(description="The whole system prompt, examples included.")
    examples: list[ContextExample] = Field(
        description="The past estimations injected into the system prompt."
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


class EstimationValidation(BaseModel):
    is_valid: bool
    task_count: int
    checks: dict[str, bool]
    issues: list[str] = Field(description="Names of the checks that failed.")


class EstimationResponse(BaseModel):
    estimation: str = Field(description="Estimation in markdown, as the model wrote it.")
    model: str
    provider: str
    finish_reason: str = Field(description="Why the model stopped generating.")
    total_hours: float | None = Field(
        description=(
            "Hours of the task breakdown added up in code; null when no task "
            "could be read from the estimation."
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
            "The estimation was served from the cache: no model was called, so the "
            "request has no tokens and no cost."
        ),
    )
    extracted_requirements: str | None = Field(
        default=None,
        description="Requirements list from the first call of 'two_phase' preprocessing.",
    )
    validation: EstimationValidation | None = None
