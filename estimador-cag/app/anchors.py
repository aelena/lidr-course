"""Anclas: lo que una conversación no puede permitirse olvidar.

La ventana deslizante descarta turnos y el resumen los parafrasea. Hay frases a las
que no se les puede hacer ninguna de las dos cosas: un contrato firmado, un
presupuesto cerrado, una norma que cumplir. Cuando un turno sale de la ventana, esas
frases se conservan literales, con las palabras del cliente.

Se ancla la **frase** y no el turno entero. Un turno puede ser el acta de una reunión
de veinte mil caracteres, y como un ancla viaja en todas las llamadas siguientes,
anclar el acta por una de sus frases costaría más que no haberla comprimido.

Todo el módulo es puro. La detección es una lista de patrones y no un modelo: un
ancla es la garantía de que algo no se pierde, así que no puede depender de una
llamada que quizá falle. Es conservadora a propósito, porque lo que no se ancla no
desaparece: pasa al resumen.
"""

import re
from collections.abc import Iterable
from typing import NamedTuple

ANCHOR_CHARS, MAX_ANCHORS = 400, 20


class Anchor(NamedTuple):
    """Una frase del cliente que se conserva literal, y las reglas que la reconocieron."""

    text: str
    reasons: tuple[str, ...]


class Rule(NamedTuple):
    """Un tipo de compromiso y cómo se reconoce.

    Si el patrón tiene un grupo `state` ("cerrado", "firmado"), una negación delante
    lo anula: "el alcance todavía no está cerrado" no compromete a nadie.
    """

    name: str
    pattern: re.Pattern[str]


def _rule(name: str, *patterns: str) -> Rule:
    return Rule(name, re.compile("|".join(patterns), re.IGNORECASE))


_CLOSED = r"cerrad|congelad|definitiv|inamovible|innegociable|fijad|\bfij[oa]s?\b|frozen|locked|fixed"

RULES = (
    _rule("nda", r"\bNDA\b|\bconfidencial(es|idad)?\b|\bnon[- ]?disclosure\b|\bconfidential(ity)?\b|\bunder embargo\b"),
    _rule("compliance", r"\b(RGPD|GDPR|LOPD(GDD)?|HIPAA|SOX|PCI[- ]?DSS|ISO[- ]?27001|FDA)\b|\besquema nacional de seguridad\b"),
    _rule("signed", r"\b(contrato|acuerdo|pliego|SOW|MSA|contract|agreement)\b.{0,40}?\b(?P<state>firmad[oa]s?|signed)\b"),
    _rule("signed", r"\b(?P<state>firmad[oa]s?|hemos firmado|firmamos|signed|countersigned)\b.{0,40}?\b(contrato|acuerdo|pliego|SOW|MSA|contract|agreement)\b"),
    _rule("scope_frozen", rf"\b(alcance|scope|backlog)\b.{{0,30}}?(?P<state>{_CLOSED})"),
    _rule("budget_locked", rf"\b(presupuesto|budget)\b.{{0,40}}?(?P<state>{_CLOSED}|aprobad|approved|capped|m[aá]ximo)"),
    _rule(
        "budget_locked",
        r"\b(m[aá]ximo|tope|techo|como mucho|no (podemos |puede |pued[ae]n? )?(pasar|superar|exceder)|cap|ceiling)\b"
        r".{0,30}?\d[\d.,]*\s*(k\b|mil\b|€|euros?\b|EUR\b)",
    ),
    _rule("deadline", rf"\b(fecha l[ií]mite|plazo|entrega|lanzamiento|deadline|go[- ]live)\b.{{0,40}}?(?P<state>{_CLOSED})"),
    _rule("deadline", r"\b(fecha l[ií]mite|deadline)\b.{0,30}?\d"),
    _rule(
        "commitment",
        r"\b(hemos acordado|queda acordado|acordamos|nos comprometemos|(obligad[oa]s?|exigid[oa]s?) por contrato"
        r"|we (have )?agreed|we (are )?commit(ted)?|contractually (bound|required|obliged))\b",
    ),
)  # fmt: skip

_NEGATED = re.compile(r"\b(no|not|nunca|never|sin|a[uú]n|todav[ií]a|yet|isn't|hasn't)\b[^,;]{0,30}$", re.IGNORECASE)
_SENTENCES = re.compile(r"(?<=[.!?;])\s+|\n+")


def _holds(rule: Rule, sentence: str) -> bool:
    """Si una frase cumple una regla sin negarla."""
    return any(
        "state" not in rule.pattern.groupindex or not _NEGATED.search(sentence[: found.start("state")])
        for found in rule.pattern.finditer(sentence)
    )


def reasons_in(text: str) -> tuple[str, ...]:
    """Los compromisos que se reconocen en un texto, sin repetir y en el orden de `RULES`."""
    return tuple(dict.fromkeys(rule.name for rule in RULES if _holds(rule, text)))


def anchors_in(text: str) -> tuple[Anchor, ...]:
    """Las frases de un texto que hay que conservar literales."""
    sentences = (sentence.strip() for sentence in _SENTENCES.split(text))
    return tuple(
        Anchor(sentence[:ANCHOR_CHARS], reasons)
        for sentence in sentences
        if (reasons := reasons_in(sentence))
    )


def anchored(known: Iterable[Anchor], texts: Iterable[str]) -> tuple[Anchor, ...]:
    """Las anclas que había y las de unos textos nuevos, sin repetir ninguna.

    Una frase que se repite pasa al final, porque el orden dice cuál es la última
    palabra. Solo se conservan las `MAX_ANCHORS` más recientes.
    """
    every = [*known, *(anchor for text in texts for anchor in anchors_in(text))]
    latest = {anchor.text.casefold(): place for place, anchor in enumerate(every)}
    return tuple(every[place] for place in sorted(latest.values()))[-MAX_ANCHORS:]
