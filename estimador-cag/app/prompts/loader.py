"""Renders the prompts of the service from versioned Jinja2 templates.

A prompt lives on disk as `app/prompts/<use case>/<version>/`:

    system.j2      what the model is told before the request
    user.j2        the block that wraps what the user sent
    conversation.j2  what it is told besides within a conversation
    examples.j2    the few-shot examples, included by system.j2
    examples.json  the data of those examples, as `Example` (optional)

A version is a folder and is never edited once it is in use: a change to the
prompt is a new folder. Each version is loaded from its own folder, so its
templates include each other by bare name and copying `v1/` to `v2/` needs no
path edited.
"""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

import structlog
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pydantic import BaseModel, TypeAdapter

from app.render import thousands
from app.schemas.result import LIMITS, PROFILES, RATES, Example
from app.sessions import Session

log = structlog.get_logger()

PROMPTS_DIR = Path(__file__).parent
ESTIMATION, PROJECT_FACTS = "estimation", "project_facts"
DEFAULT_VERSION = "v1"
ROLES = ("system", "user")
_EXAMPLES = TypeAdapter(list[Example])


class UnknownPromptVersionError(LookupError):
    """No folder holds that version of the prompt."""

    def __init__(self, use_case: str, version: str) -> None:
        known = ", ".join(prompt_versions(use_case)) or "none"
        super().__init__(f"Unknown version '{version}' of the {use_case} prompt. Known: {known}.")
        self.use_case, self.version = use_case, version


def prompt_versions(use_case: str = ESTIMATION) -> list[str]:
    """The versions of a prompt found on disk, oldest first."""
    folders = (PROMPTS_DIR / use_case).glob("*/system.j2")
    return sorted(template.parent.name for template in folders)


def load_examples(use_case: str = ESTIMATION, version: str = DEFAULT_VERSION) -> list[Example]:
    """The few-shot examples of a version; none when it has no examples.json.

    They are read with the schema the model has to fill, so an example can
    never teach a shape that would be rejected in an answer.
    """
    path = PROMPTS_DIR / use_case / version / "examples.json"
    return _EXAMPLES.validate_json(path.read_bytes()) if path.is_file() else []


@lru_cache
def _environment(use_case: str, version: str) -> Environment:
    """The templates of one version. The name is checked against the folders on
    disk before it is ever used as a path."""
    if version not in prompt_versions(use_case):
        raise UnknownPromptVersionError(use_case, version)
    environment = Environment(
        loader=FileSystemLoader(PROMPTS_DIR / use_case / version),
        undefined=StrictUndefined,  # a typo in a template fails the render, not the answer
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,  # prompts are plain text, not HTML
    )
    environment.filters["thousands"] = thousands
    environment.globals |= {
        "examples": load_examples(use_case, version),
        "rates": RATES,
        "profiles": PROFILES,
        "limits": LIMITS,
    }
    return environment


def fingerprint(text: str) -> str:
    """Short, stable name of a rendered prompt, to find it again in the logs."""
    return sha256(text.encode()).hexdigest()[:12]


def render_prompt(use_case: str, version: str, context: dict[str, Any]) -> tuple[str, str]:
    """Render the (system, user) pair of a prompt and leave a trace of what was rendered."""
    environment = _environment(use_case, version)
    system, user = (
        environment.get_template(f"{role}.j2").render(context).strip() for role in ROLES
    )
    log.info(
        "prompt_rendered",
        use_case=use_case,
        prompt_version=version,
        system_sha256=fingerprint(system),
        user_sha256=fingerprint(user),
        system_chars=len(system),
        user_chars=len(user),
    )
    return system, user


def render_estimation_prompt(
    request: BaseModel, version: str = DEFAULT_VERSION, session: Session | None = None
) -> tuple[str, str]:
    """The system and user messages that ask the model for an estimation.

    The fields of the request are the variables of the templates, enums as
    their values. The system message depends only on the options of the
    request, never on the description, so it repeats from call to call.

    In a conversation it ends with the facts of the project, and the documents
    go with the user message. They come last so that all that repeats from call
    to call is still one prefix, the part providers can cache.
    """
    conversation = {
        "metadata": session and session.metadata,
        "documents": [*session.documents.values()] if session else [],
        "follow_up": bool(session and session.history.total),
    }
    return render_prompt(ESTIMATION, version, request.model_dump(mode="json") | conversation)
