"""Quién va a leer la estimación. Funciones puras: ni modelo ni conversación."""

import pytest

from app.sessions import ProjectMetadata
from app.tiers import Audience, Tier, resolve

NOTHING = ProjectMetadata()
EXECUTIVE = Audience(Tier.EXECUTIVE, "executive_reader")


@pytest.mark.parametrize(
    ("message", "tier", "rule"),
    [
        ("Lo presentamos al comité de dirección el lunes.", "executive", "executive_reader"),
        ("It is for the board.", "executive", "executive_reader"),
        ("Es para el equipo técnico.", "developer", "developer_reader"),
        ("Lo va a revisar el CTO.", "developer", "developer_reader"),
        ("Es para la jefa de proyecto.", "pm", "pm_reader"),
        ("Todo esto va con NDA.", "executive", "nda_detected"),
        ("Hay que cumplir el RGPD.", "executive", "regulatory_context"),
        ("Microservicios en Docker con Kafka.", "developer", "technical_audience"),
    ],
)
def test_a_sign_in_the_message_decides(message, tier, rule):
    assert resolve(message, NOTHING) == (tier, rule)


@pytest.mark.parametrize(
    "message",
    [
        "Una app para que los socios de un club de pádel reserven pista.",
        "Ahora corre en Docker.",  # un término suelto lo dice cualquiera
        "Docker, docker y más Docker.",  # y repetirlo no lo hace técnico
        "La dirección de entrega se valida con un mapa.",
        "El sistema asigna un programador a cada tarea.",
    ],
)
def test_what_is_not_a_sign_decides_nothing(message):
    assert resolve(message, NOTHING) == Audience()


def test_the_reader_somebody_names_wins_over_the_words_used():
    message = "Microservicios en Docker con Kafka. Es para el comité."

    assert resolve(message, NOTHING).tier == Tier.EXECUTIVE


@pytest.mark.parametrize(
    ("known", "rule"),
    [
        (ProjectMetadata(agreed_scope="Historia clínica conforme al RGPD."), "regulatory_context"),
        (ProjectMetadata(mentioned_technologies=["PCI-DSS"]), "regulatory_context"),
        (ProjectMetadata(assumed_team_size=2), "small_team"),
        (ProjectMetadata(assumed_team_size=3), "default"),
    ],
)
def test_the_memory_decides_when_the_message_does_not(known, rule):
    assert resolve("Sin pagos.", known).rule == rule


def test_a_turn_without_signs_inherits_the_audience_it_had():
    second = resolve("Sin pagos.", NOTHING, EXECUTIVE)

    assert second == (Tier.EXECUTIVE, "inherited")
    assert resolve("Y sin torneos.", NOTHING, second) == second


def test_an_audience_asked_for_wins_and_is_not_inherited():
    asked = resolve("Es para el comité.", NOTHING, EXECUTIVE, Tier.DEVELOPER)

    assert asked == (Tier.DEVELOPER, "explicit")
    assert resolve("Sin pagos.", NOTHING, asked) == Audience()
