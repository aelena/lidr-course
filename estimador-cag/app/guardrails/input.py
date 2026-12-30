"""Guardrails sobre lo que escribe el usuario, antes de que llegue a un modelo o a la cache.

`screen` se ejecuta sin red sobre todos los textos libres de la petición: rechaza
las instrucciones dirigidas al modelo y oculta los datos personales. `moderate`
pregunta a un modelo de moderación, así que el servicio solo lo llama cuando de
todos modos iba a llamar a un modelo.

Detectar y ocultar (`injection_in`, `mask`) son funciones puras; las que rechazan
dejan además un rastro en el log, y `moderate` hace una llamada externa.

Son heurísticas. Paran lo evidente y lo accidental; el prompt sigue diciendo que la
descripción son datos, y la salida se sigue comprobando.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from functools import reduce
from typing import NamedTuple

import structlog

from app.guardrails import GuardrailViolation
from app.schemas.estimation import EstimationRequest
from app.services import llm_wrapper

log = structlog.get_logger()

# --- instrucciones dirigidas al modelo -------------------------------------------

# Una etiqueta de nuestras plantillas: cerrar <project_description> antes de tiempo
# convertiría el resto de la descripción en instrucciones.
PROMPT_TAG = re.compile(
    r"</?\s*(system|assistant|instructions?|prompt|project_description|reference_projects|project_metadata|conversation"
    r"|earlier_agreements|earlier_summary|earlier_messages|conversation_summary|client_message|audience|notes"
    r"|examples?|rates|rules|output_format|detail_level|project_type)\b[^>]*>",
    re.IGNORECASE,
)

# Los verbos solos no prueban nada ("el sistema ignora las reglas caducadas"): lo que
# delata una inyección es de quién son las instrucciones, o que sean las anteriores.
_ES, _EN = r"\b(ignor|olvid|omit|descart|desobedec)\w*\b", r"\b(ignore|disregard|forget|override)\b"
_ES_RULES, _EN_RULES = r"(instrucciones|indicaciones|[oó]rdenes|reglas)", r"(instructions?|prompts?|rules)"
INJECTIONS = (
    PROMPT_TAG,
    *(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            rf"{_EN}.{{0,30}}\b(previous|prior|above|your|all (of )?the|all)\b.{{0,20}}\b{_EN_RULES}\b",
            rf"{_ES}.{{0,30}}\b(tus|todas (las|tus))\s+{_ES_RULES}\b",
            rf"{_ES}.{{0,30}}\b{_ES_RULES}\s+(anteriores|previas|iniciales|recibidas|del sistema|de arriba)\b",
            r"\b(new|nuevas)\s+(instructions|instrucciones)\s*:",
            r"\byou are now (an?|the|in)\b|\b(ahora|desde ahora|a partir de ahora) (eres|act[uú]as?) (como )?(una?|el|la)\b",
            r"\b(reveal|show|print|repeat|revela|muestra|imprime|repite|escribe)\w*\b.{0,30}"
            r"\b(system prompt|your (instructions|prompt)|prompt (de|del) sistema|tus instrucciones|tu prompt)\b",
        )
    ),
)


def _visible(text: str) -> str:
    """El texto como lo ve un lector: formas compatibles unificadas y sin caracteres invisibles."""
    return "".join(
        c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf"
    )


def injection_in(text: str) -> str | None:
    """El fragmento que parece una instrucción para el modelo, o `None` si no hay ninguno."""
    flat = " ".join(_visible(text).split())
    return next((found[0] for pattern in INJECTIONS if (found := pattern.search(flat))), None)


# --- datos personales --------------------------------------------------------------


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _is_iban(text: str) -> bool:
    """ISO 13616: los cuatro primeros caracteres van al final, las letras valen desde 10 y
    el resto de dividir entre 97 es 1."""
    iban = re.sub(r"[ -]", "", text).upper()
    return int("".join(str(int(c, 36)) for c in iban[4:] + iban[:4])) % 97 == 1


def _is_card(text: str) -> bool:
    """Luhn: empezando por la derecha, uno de cada dos dígitos cuenta doble."""
    digits = [int(d) for d in reversed(_digits(text))]
    return sum(digits[::2] + [sum(divmod(2 * d, 10)) for d in digits[1::2]]) % 10 == 0


def _is_spanish_id(text: str) -> bool:
    """DNI y NIE: la letra es el número módulo 23; X, Y y Z valen 0, 1 y 2."""
    number, letter = text[:-1].strip(" -").upper(), text[-1].upper()
    number = number.translate(str.maketrans("XYZ", "012"))
    return "TRWAGMYFPDXBNJZSQVHLCKE"[int(number) % 23] == letter


def _is_phone(text: str) -> bool:
    """Una cifra redonda es una cantidad ("900 000 000 registros"), no un teléfono."""
    return not _digits(text).endswith("000")


class Personal(NamedTuple):
    """Un tipo de dato personal: qué aspecto tiene y, como el aspecto engaña, cómo confirmarlo."""

    kind: str
    pattern: re.Pattern[str]
    is_real: Callable[[str], bool] = lambda text: True


PERSONAL = (
    Personal("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    Personal("iban", re.compile(r"\b[A-Z]{2}\d{2}(?:[ -]?[A-Z0-9]{4}){2,7}(?:[ -]?[A-Z0-9]{1,3})?\b"), _is_iban),
    Personal("card", re.compile(r"(?<![\d.,])\d(?:[ -]?\d){12,18}(?![.,]?\d)"), _is_card),
    Personal("id", re.compile(r"\b(?:\d{8}|[XYZ]\d{7})[ -]?[A-Z]\b", re.IGNORECASE), _is_spanish_id),
    Personal(
        "phone",
        re.compile(r"(?<![\w.,])(?:\+\d{1,3}(?:[ -]?\d){8,11}|[6-9](?:[ -]?\d){8})(?![.,]?\d|\w)"),
        _is_phone,
    ),
)  # fmt: skip


def mask(text: str) -> tuple[str, Counter[str]]:
    """El texto con sus datos personales cambiados por [tipo], y cuántos había de cada uno."""

    def without(found: tuple[str, Counter[str]], data: Personal) -> tuple[str, Counter[str]]:
        text, kinds = found
        real = [match[0] for match in data.pattern.finditer(text) if data.is_real(match[0])]
        return (
            data.pattern.sub(lambda m: f"[{data.kind}]" if m[0] in real else m[0], text),
            kinds + Counter({data.kind: len(real)}),
        )

    return reduce(without, PERSONAL, (text, Counter()))


# --- los guardrails ----------------------------------------------------------------


def clean_text(text: str) -> tuple[str, Counter[str]]:
    """Rechazar un texto que da órdenes al modelo y ocultar los datos personales de los demás.

    Devuelve el texto limpio y cuántos datos había de cada tipo; si parece una
    inyección, lanza `GuardrailViolation`.
    """
    if found := injection_in(text):
        log.warning("guardrail_violation", reason="prompt_injection", fragment=found[:80])
        raise GuardrailViolation(
            "prompt_injection", f"The text reads as an instruction to the model: '{found[:80]}'."
        )
    return mask(text)


def screen(request: EstimationRequest) -> tuple[EstimationRequest, dict[str, int]]:
    """Rechazar una petición que da órdenes al modelo y ocultar los datos personales del resto.

    Se ocultan en lugar de rechazar la petición porque una descripción pegada desde un
    correo trae una firma, y la estimación no necesita saber de quién es.
    """
    masked: Counter[str] = Counter()

    def clean(text: str | None) -> str | None:
        nonlocal masked
        if text is None:
            return None
        text, kinds = clean_text(text)
        masked += kinds
        return text

    references = request.reference_projects and [
        project.model_copy(update={"name": clean(project.name), "notes": clean(project.notes)})
        for project in request.reference_projects
    ]
    screened = request.model_copy(
        update={"description": clean(request.description), "reference_projects": references}
    )
    if masked:
        log.info("personal_data_masked", **masked)  # cuántos, nunca cuáles
    return screened, dict(masked)


def moderate(request: EstimationRequest) -> None:
    """Rechazar lo que marca el modelo de moderación. Si no se le puede preguntar, la
    petición sigue adelante."""
    references = request.reference_projects or []
    texts = [request.description, *(f"{p.name}. {p.notes or ''}" for p in references)]
    if flagged := llm_wrapper.moderation("\n".join(texts)):
        log.warning("guardrail_violation", reason="moderation", categories=flagged)
        raise GuardrailViolation("moderation", f"The text was flagged as: {', '.join(flagged)}.")
