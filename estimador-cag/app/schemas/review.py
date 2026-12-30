"""Los contratos del patrón Actor-Critic-Boss.

El crítico no da un veredicto ni enumera defectos: rellena un `Audit`, que es un cotejo.
Para cada cosa que pidió el cliente, qué parte de la estimación la cubre; para cada fase,
a qué responde y cuántas horas le parecen normales. Los defectos (`Issue`) y su gravedad
los deduce el código (`app/boss.py`).

Está medido con gpt-4o-mini: si se le piden defectos, los encuentra siempre, también en
estimaciones correctas. Cotejar lo hace bien.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.result import Prose

Category = Literal["missing_work", "unrequested_work", "unrealistic_hours", "phase_imbalance"]
Severity = Literal["critical", "major", "minor"]
Decision = Literal["accept", "iterate", "synthesize", "unreviewed"]


# ---------------------------------------------------------------------------
# Lo que escribe el crítico
# ---------------------------------------------------------------------------


class Requirement(BaseModel):
    """Algo que pidió el cliente y dónde lo recoge la estimación."""

    model_config = ConfigDict(json_schema_extra={"description": "One thing the client asked for."})

    asked: Prose = Field(description="The feature, integration or platform, in the client's words.")
    covered_by: str = Field(
        description="The words of the phases that deal with it, even in passing. Empty only if no "
        "phase does."
    )


class PhaseCheck(BaseModel):
    """Una fase de la estimación: a qué responde y qué horas serían normales."""

    model_config = ConfigDict(json_schema_extra={"description": "One phase of the estimation."})

    phase: int = Field(description="Its number in the list of phases.")
    answers_to: str = Field(
        description="The words of the client it answers to, or \"delivery\" for the usual work of "
        "any project: analysis, design, architecture, access, testing, deployment, publishing, "
        "management, training. Empty only if nothing asks for it or the client ruled it out."
    )
    usual_hours_min: int = Field(description="Fewest hours an experienced team would need for it.")
    usual_hours_max: int = Field(
        description="Most hours an experienced team would need for it. 0 if nobody asked for it."
    )


class Audit(BaseModel):
    """El cotejo que rellena el crítico."""

    model_config = ConfigDict(
        json_schema_extra={"description": "The check of an estimation somebody else wrote."}
    )

    # Lo excluido tiene su propio sitio para que no acabe entre lo pedido ("sin torneos").
    ruled_out: list[str] = Field(
        description="What the client says the project does not include. Usually empty."
    )
    requirements: list[Requirement] = Field(
        description="Everything the client wants built. Never what was ruled out."
    )
    phases: list[PhaseCheck] = Field(description="Every phase of the estimation, in order.")


# ---------------------------------------------------------------------------
# Lo que se deduce de ello
# ---------------------------------------------------------------------------


class Issue(BaseModel):
    """Un defecto concreto de una estimación."""

    category: Category
    severity: Severity
    field: str = Field(description='Where it is: "phases", "phases[2].hours".')
    problem: str = Field(description="What is wrong, in one sentence with the evidence.")


class Round(BaseModel):
    """Una vuelta del bucle: un borrador, sus defectos y lo que decidió el boss."""

    decision: Decision
    total_hours: int = Field(description="Hours of the draft of this round.")
    issues: list[Issue] | None = Field(description="Null when the critic could not be asked.")


class ReviewTrace(BaseModel):
    """La auditoría completa de una estimación revisada."""

    decision: Decision = Field(
        description=(
            "`accept`: nothing serious was found. `synthesize`: there still was when the "
            "rounds ran out, so the best draft is returned with less confidence. `unreviewed`: "
            "the critic could not be asked."
        )
    )
    chosen_round: int = Field(description="The round whose draft was returned, from 1.")
    rounds: list[Round]
