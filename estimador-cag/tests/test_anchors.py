"""Qué frases se anclan y cuáles no. Funciones puras: ni modelo ni conversación."""

import pytest

from app.anchors import ANCHOR_CHARS, MAX_ANCHORS, anchored, anchors_in, reasons_in


@pytest.mark.parametrize(
    ("sentence", "reason"),
    [
        ("El contrato está firmado desde ayer.", "signed"),
        ("Hemos firmado el acuerdo con la gestora.", "signed"),
        ("The SOW was signed last week.", "signed"),
        ("El alcance queda cerrado.", "scope_frozen"),
        ("The scope is frozen.", "scope_frozen"),
        ("El presupuesto está aprobado en 30.000 €.", "budget_locked"),
        ("Como mucho podemos gastar 40.000 euros.", "budget_locked"),
        ("No podemos pasar de 25k.", "budget_locked"),
        ("La fecha límite es el 3 de marzo.", "deadline"),
        ("La entrega es inamovible.", "deadline"),
        ("Hay que cumplir el RGPD.", "compliance"),
        ("We need HIPAA compliance.", "compliance"),
        ("Esto es confidencial.", "nda"),
        ("Queda acordado que no habrá app de Android.", "commitment"),
    ],
)
def test_a_commitment_is_recognised(sentence, reason):
    assert reason in reasons_in(sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        "Una app para que los socios reserven pista y paguen.",
        "El alcance todavía no está cerrado.",
        "Aún no hay un presupuesto aprobado.",
        "The contract is not signed yet.",
        "El sistema envía un contrato para que el cliente lo firme.",
        "Queremos un panel con el presupuesto de cada obra.",
        "La entrega de pedidos se sigue en un mapa.",
        "Hasta 3 pistas por club.",
    ],
)
def test_what_commits_nobody_is_not_an_anchor(sentence):
    assert reasons_in(sentence) == ()


def test_a_later_negation_does_not_undo_the_commitment():
    assert reasons_in("El alcance está cerrado y no incluye pagos.") == ("scope_frozen",)


def test_only_the_sentences_that_commit_are_kept_and_word_for_word():
    minutes = "Hablamos del diseño. El presupuesto está cerrado en 30.000 €.\nQuieren un panel. Hay NDA."

    assert [anchor.text for anchor in anchors_in(minutes)] == [
        "El presupuesto está cerrado en 30.000 €.",
        "Hay NDA.",
    ]


def test_a_repeated_anchor_moves_to_the_end_instead_of_repeating():
    known = anchored((), ["Hay NDA.", "El alcance está cerrado."])

    assert [a.text for a in anchored(known, ["hay nda."])] == ["El alcance está cerrado.", "hay nda."]


def test_the_anchors_have_a_limit_in_size_and_number():
    """Viajan en todas las llamadas siguientes."""
    many = anchored((), [f"El presupuesto {n} está cerrado. " for n in range(MAX_ANCHORS + 5)])
    (long,) = anchors_in("Hay NDA " + "x" * 1000)

    assert len(many) == MAX_ANCHORS and many[-1].text.startswith(f"El presupuesto {MAX_ANCHORS + 4}")
    assert len(long.text) == ANCHOR_CHARS
