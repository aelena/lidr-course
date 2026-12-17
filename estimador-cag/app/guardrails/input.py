"""Guards on what the user writes, before any of it reaches a model or the cache.

`screen` runs offline on every free text of the request: it refuses instructions
aimed at the model and masks personal data. `moderate` asks a moderation model,
so the service only calls it when a model is about to be called anyway.

These are heuristics. They stop the obvious and the accidental; the prompt still
says that the description is data, and the output is still checked.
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

# --- instructions aimed at the model ---------------------------------------------

# A tag of our own templates: closing <project_description> early would turn the
# rest of the description into instructions.
PROMPT_TAG = re.compile(
    r"</?\s*(system|assistant|instructions?|prompt|project_description|reference_projects|project_metadata|conversation"
    r"|examples?|rates|rules|output_format|detail_level|project_type)\b[^>]*>",
    re.IGNORECASE,
)

# The verbs alone prove nothing ("el sistema ignora las reglas caducadas"): what
# gives an injection away is whose instructions they are, or that they came before.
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
    """The text as a reader sees it: compatible forms unified, invisible characters out."""
    return "".join(
        c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf"
    )


def injection_in(text: str) -> str | None:
    """The fragment that reads as an instruction to the model, if there is one."""
    flat = " ".join(_visible(text).split())
    return next((found[0] for pattern in INJECTIONS if (found := pattern.search(flat))), None)


# --- personal data -----------------------------------------------------------------


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _is_iban(text: str) -> bool:
    """ISO 13616: the first four characters go last, letters count from 10, and 97 leaves 1."""
    iban = re.sub(r"[ -]", "", text).upper()
    return int("".join(str(int(c, 36)) for c in iban[4:] + iban[:4])) % 97 == 1


def _is_card(text: str) -> bool:
    """Luhn: every second digit from the right counts double."""
    digits = [int(d) for d in reversed(_digits(text))]
    return sum(digits[::2] + [sum(divmod(2 * d, 10)) for d in digits[1::2]]) % 10 == 0


def _is_spanish_id(text: str) -> bool:
    """DNI and NIE: the letter is the number modulo 23; X, Y and Z stand for 0, 1 and 2."""
    number, letter = text[:-1].strip(" -").upper(), text[-1].upper()
    number = number.translate(str.maketrans("XYZ", "012"))
    return "TRWAGMYFPDXBNJZSQVHLCKE"[int(number) % 23] == letter


def _is_phone(text: str) -> bool:
    """Round figures are amounts ("900 000 000 registros"), not phone numbers."""
    return not _digits(text).endswith("000")


class Personal(NamedTuple):
    """A kind of personal data: how it looks and, since looks deceive, how to be sure."""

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
    """The text with its personal data replaced by [kind], and how much there was of each."""

    def without(found: tuple[str, Counter[str]], data: Personal) -> tuple[str, Counter[str]]:
        text, kinds = found
        real = [match[0] for match in data.pattern.finditer(text) if data.is_real(match[0])]
        return (
            data.pattern.sub(lambda m: f"[{data.kind}]" if m[0] in real else m[0], text),
            kinds + Counter({data.kind: len(real)}),
        )

    return reduce(without, PERSONAL, (text, Counter()))


# --- the guards --------------------------------------------------------------------


def clean_text(text: str) -> tuple[str, Counter[str]]:
    """Refuse a text that gives orders to the model; mask the personal data of any other."""
    if found := injection_in(text):
        log.warning("guardrail_violation", reason="prompt_injection", fragment=found[:80])
        raise GuardrailViolation(
            "prompt_injection", f"The text reads as an instruction to the model: '{found[:80]}'."
        )
    return mask(text)


def screen(request: EstimationRequest) -> tuple[EstimationRequest, dict[str, int]]:
    """Refuse a request that gives orders to the model; mask the personal data of the rest.

    Masking instead of refusing: a description pasted from an email carries a
    signature, and the estimation does not need to know whose it is.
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
        log.info("personal_data_masked", **masked)  # how much, never what
    return screened, dict(masked)


def moderate(request: EstimationRequest) -> None:
    """Refuse what the moderation model flags. If it cannot be asked, the request goes on."""
    references = request.reference_projects or []
    texts = [request.description, *(f"{p.name}. {p.notes or ''}" for p in references)]
    if flagged := llm_wrapper.moderation("\n".join(texts)):
        log.warning("guardrail_violation", reason="moderation", categories=flagged)
        raise GuardrailViolation("moderation", f"The text was flagged as: {', '.join(flagged)}.")
