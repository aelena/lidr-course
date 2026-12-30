"""Lo que escribe el modelo: una estimación como datos.

`Estimation` es a la vez el contrato que el proveedor está obligado a rellenar y el
objeto que devuelve la API. Se diferencian en lo que se calcula: el modelo da el
tamaño de las fases y dice qué perfil hace cada una; las tarifas, los costes y los
totales salen de aquí. El modelo nunca suma, así que no puede sumar mal.
"""

from enum import StrEnum
from typing import Annotated, Literal, NamedTuple, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, computed_field, model_validator


class Profile(StrEnum):
    DEVELOPMENT = "development"
    DESIGN = "design"
    QA = "qa"
    ANALYSIS = "analysis"


# EUR por hora, sin IVA. El prompt cita esta tabla; ningún otro sitio define un precio.
RATES: dict[Profile, int] = {
    Profile.DEVELOPMENT: 55,
    Profile.DESIGN: 45,
    Profile.QA: 40,
    Profile.ANALYSIS: 60,
}


# Lo que hace cada perfil, para el prompt.
PROFILES: dict[Profile, str] = {
    Profile.DEVELOPMENT: "Any programming: backend, web, mobile, deployment.",
    Profile.DESIGN: "UI/UX design.",
    Profile.QA: "Testing and QA.",
    Profile.ANALYSIS: "Analysis, data engineering, data migration and third-party integrations.",
}


class Limits(NamedTuple):
    """Lo que un nivel de detalle permite o exige: el prompt lo pide y el guardrail de salida
    lo comprueba."""

    summary_phases: int = 5
    detailed_risks: int = 3
    estimable_pct: int = 30  # por debajo de esta confianza no hay cifras que enseñar


LIMITS = Limits()


def _written(text: str) -> str:
    if not (text := text.strip()):
        raise ValueError("must not be blank")
    return text


def _positive(number: int) -> int:
    if number < 1:
        raise ValueError("must be at least 1")
    return number


# Validadores, y no `min_length` o `ge`: esas palabras clave viajarían en el JSON schema,
# y los proveedores rechazan un schema estricto con palabras clave que no admiten.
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
    """La estimación de un proyecto de software."""

    # La descripción del schema la lee el modelo: es parte del prompt, no documentación.
    model_config = ConfigDict(
        json_schema_extra={"description": "The estimation of a software project."}
    )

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
        # Si no hay nada que estimar, no hay equipo ni duración que pedir.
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
        """La estimación solo con lo que incluye un nivel de detalle."""
        if level == "detailed":
            return self
        phases = [phase.model_copy(update={"assumptions": []}) for phase in self.phases]
        return self.model_copy(update={"phases": phases, "risks": []})

    def as_written(self) -> str:
        """El JSON tal como lo escribe el modelo: sin lo que se calcula."""
        return self.model_dump_json(exclude_computed_fields=True)


class Example(BaseModel):
    """Un proyecto anterior de la agencia y la estimación que recibió."""

    description: str
    estimation: Estimation
