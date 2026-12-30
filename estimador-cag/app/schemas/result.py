"""What the model writes: an estimation as data.

`Estimation` is both the contract the provider is forced to fill and the object
the API returns. They differ in what is computed: the model sizes the phases
and says which profile does each; rates, costs and totals are worked out here.
The model never adds, so it cannot add wrong.
"""

from enum import StrEnum
from typing import Annotated, Literal, NamedTuple, Self

from pydantic import AfterValidator, BaseModel, Field, computed_field, model_validator


class Profile(StrEnum):
    DEVELOPMENT = "development"
    DESIGN = "design"
    QA = "qa"
    ANALYSIS = "analysis"


# EUR per hour, excluding VAT. The prompt quotes this table; nothing else defines a price.
RATES: dict[Profile, int] = {
    Profile.DEVELOPMENT: 55,
    Profile.DESIGN: 45,
    Profile.QA: 40,
    Profile.ANALYSIS: 60,
}


# What each profile does, for the prompt.
PROFILES: dict[Profile, str] = {
    Profile.DEVELOPMENT: "Any programming: backend, web, mobile, deployment.",
    Profile.DESIGN: "UI/UX design.",
    Profile.QA: "Testing and QA.",
    Profile.ANALYSIS: "Analysis, data engineering, data migration and third-party integrations.",
}


class Limits(NamedTuple):
    """What a level of detail allows or demands: the prompt asks for it, the output guard checks it."""

    summary_phases: int = 5
    detailed_risks: int = 3
    estimable_pct: int = 30  # below this confidence there are no figures to show


LIMITS = Limits()


def _written(text: str) -> str:
    if not (text := text.strip()):
        raise ValueError("must not be blank")
    return text


def _positive(number: int) -> int:
    if number < 1:
        raise ValueError("must be at least 1")
    return number


# Validators, not `min_length` or `ge`: those keywords would travel in the JSON
# schema, and providers reject a strict schema with keywords they do not support.
Prose = Annotated[str, AfterValidator(_written)]
Count = Annotated[int, AfterValidator(_positive)]


class Phase(BaseModel):
    name: Prose = Field(description="Short name of the phase.")
    covers: Prose = Field(description="What the phase covers.")
    profile: Profile = Field(description="Who does the work; it sets the hourly rate.")
    hours: Count = Field(description="Hours of work, at least 1.")
    assumptions: list[Prose] = Field(
        description="What the phase takes for granted. Empty unless the detail level asks for it."
    )

    @computed_field
    @property
    def cost_eur(self) -> int:
        return self.hours * RATES[self.profile]


class Risk(BaseModel):
    risk: Prose
    mitigation: Prose


class Estimation(BaseModel):
    """The estimation of a software project."""

    language: Literal["es", "en"] = Field(
        description="Language of the estimation: that of the project description, or en."
    )
    title: Prose = Field(description="Name of the project.")
    phases: list[Phase] = Field(
        description="The work, in order. Empty only when the project cannot be estimated."
    )
    team: str = Field(description="Recommended team: roles and headcount.")
    weeks_min: int = Field(description="Shortest plausible duration, in weeks.")
    weeks_max: int = Field(description="Longest plausible duration, in weeks.")
    risks: list[Risk] = Field(description="Empty unless the detail level asks for them.")
    caveat: Prose = Field(
        description="What the figures depend on most; what is missing, if there are no phases."
    )
    confidence_pct: int = Field(description="Confidence in the estimation, from 0 to 100.")

    @model_validator(mode="after")
    def in_range(self) -> Self:
        # With nothing to estimate there is no team and no duration to ask for.
        if self.phases and not self.team.strip():
            raise ValueError("team must not be blank")
        if self.phases and not 1 <= self.weeks_min <= self.weeks_max:
            raise ValueError("weeks_min must be at least 1 and not greater than weeks_max")
        if not 0 <= self.confidence_pct <= 100:
            raise ValueError("confidence_pct must be between 0 and 100")
        return self

    @computed_field
    @property
    def total_hours(self) -> int:
        return sum(phase.hours for phase in self.phases)

    @computed_field
    @property
    def total_cost_eur(self) -> int:
        return sum(phase.cost_eur for phase in self.phases)

    def at(self, level: str) -> Self:
        """The estimation with only what a level of detail includes."""
        if level == "detailed":
            return self
        phases = [phase.model_copy(update={"assumptions": []}) for phase in self.phases]
        return self.model_copy(update={"phases": phases, "risks": []})

    def as_written(self) -> str:
        """The JSON as the model writes it: without what is computed."""
        return self.model_dump_json(exclude_computed_fields=True)


class Example(BaseModel):
    """A past project of the agency, and the estimation it got."""

    description: str
    estimation: Estimation
