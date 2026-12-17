"""Error responses as Problem Details (RFC 9457), `application/problem+json`.

Every error the API returns has the same shape, whether it comes from request
validation, from an HTTP error raised by the framework, from the LLM provider
or from a bug.
"""

from collections.abc import Callable
from http import HTTPStatus
from typing import Any

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.attachments import AttachmentError
from app.guardrails import GuardrailViolation
from app.services.budget import BudgetExceededError, seconds_until_reset
from app.services.llm_service import LLMServiceError
from app.sessions import SessionBusyError, SessionNotFoundError

log = structlog.get_logger()

PROBLEM_JSON = "application/problem+json"

# Problem types of this API. They identify the kind of problem; they are not links.
VALIDATION_ERROR = "urn:estimador-cag:problem:validation-error"
LLM_PROVIDER_ERROR = "urn:estimador-cag:problem:llm-provider-error"
GUARDRAIL_VIOLATION = "urn:estimador-cag:problem:guardrail-violation"
BUDGET_EXCEEDED = "urn:estimador-cag:problem:budget-exceeded"
ATTACHMENT_REJECTED = "urn:estimador-cag:problem:attachment-rejected"
SESSION_NOT_FOUND = "urn:estimador-cag:problem:session-not-found"
SESSION_BUSY = "urn:estimador-cag:problem:session-busy"
GENERIC = "about:blank"  # RFC 9457: the problem has no meaning beyond its HTTP status


class ProblemDetails(BaseModel):
    type: str = Field(default=GENERIC, description="URI that identifies the kind of problem.")
    title: str = Field(description="Short summary, the same for every problem of this type.")
    status: int = Field(description="HTTP status code.")
    detail: str | None = Field(default=None, description="What went wrong this time.")
    instance: str | None = Field(default=None, description="Path of the request that failed.")
    reason: str | None = Field(
        default=None,
        description=(
            "Guardrail problems: `prompt_injection` or `moderation`. Attachment problems: "
            "`unsupported`, `too_large`, `too_many`, `unreadable` or `no_text`."
        ),
    )
    errors: list[dict[str, str]] | None = Field(
        default=None,
        description=(
            "Validation problems only: one entry per invalid field, with a JSON "
            "`pointer` into the request body and a `detail`."
        ),
    )


def problem(
    status: int,
    *,
    type: str = GENERIC,
    title: str | None = None,
    detail: str | None = None,
    instance: str | None = None,
    **extensions: Any,
) -> dict[str, Any]:
    """Build a problem object; the title defaults to the HTTP reason phrase."""
    return ProblemDetails(
        type=type,
        title=title or HTTPStatus(status).phrase,
        status=status,
        detail=detail,
        instance=instance,
        **extensions,
    ).model_dump(exclude_none=True)


def llm_provider_problem(error: LLMServiceError, instance: str | None = None) -> dict[str, Any]:
    """The provider failed or answered nothing usable: an upstream error, hence 502."""
    return problem(
        HTTPStatus.BAD_GATEWAY,
        type=LLM_PROVIDER_ERROR,
        title="The LLM provider could not generate the estimation",
        detail=str(error),
        instance=instance,
    )


def budget_exceeded_problem(
    error: BudgetExceededError, instance: str | None = None
) -> dict[str, Any]:
    """The daily budget is spent: the client has to wait for the next UTC day, hence 429."""
    return problem(
        HTTPStatus.TOO_MANY_REQUESTS,
        type=BUDGET_EXCEEDED,
        title="The daily budget has been reached",
        detail=f"{error} No more calls to the model until 00:00 UTC.",
        instance=instance,
    )


def guardrail_problem(error: GuardrailViolation, instance: str | None = None) -> dict[str, Any]:
    """The request is well formed but the service will not send it to the model, hence 400."""
    return problem(
        HTTPStatus.BAD_REQUEST,
        type=GUARDRAIL_VIOLATION,
        title="The request was refused by a guardrail",
        detail=str(error),
        instance=instance,
        reason=error.reason,
    )


ATTACHMENT_STATUS = {
    "unsupported": HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
    "too_large": HTTPStatus.CONTENT_TOO_LARGE,
}


def attachment_problem(error: AttachmentError, instance: str | None = None) -> dict[str, Any]:
    """A file the service cannot use: of another kind, too large, or with nothing to read."""
    return problem(
        ATTACHMENT_STATUS.get(error.reason, HTTPStatus.UNPROCESSABLE_CONTENT),
        type=ATTACHMENT_REJECTED,
        title="An attachment cannot be used",
        detail=str(error),
        instance=instance,
        reason=error.reason,
    )


def session_not_found_problem(
    error: SessionNotFoundError, instance: str | None = None
) -> dict[str, Any]:
    """Conversations live in memory, so a client has to be ready to start another one."""
    return problem(
        HTTPStatus.NOT_FOUND,
        type=SESSION_NOT_FOUND,
        title="The conversation does not exist",
        detail=str(error),
        instance=instance,
    )


def session_busy_problem(error: SessionBusyError, instance: str | None = None) -> dict[str, Any]:
    """Turns go one at a time."""
    return problem(
        HTTPStatus.CONFLICT,
        type=SESSION_BUSY,
        title="The conversation is busy",
        detail=str(error),
        instance=instance,
    )


# The failures of the service itself, for whoever has to report one without a response.
SERVICE_PROBLEMS: dict[type[Exception], Callable[..., dict[str, Any]]] = {
    LLMServiceError: llm_provider_problem,
    BudgetExceededError: budget_exceeded_problem,
    GuardrailViolation: guardrail_problem,
    AttachmentError: attachment_problem,
    SessionNotFoundError: session_not_found_problem,
    SessionBusyError: session_busy_problem,
}


def _response(body: dict[str, Any], headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(body, status_code=body["status"], media_type=PROBLEM_JSON, headers=headers)


def _pointer(location: tuple[Any, ...]) -> str:
    """('body', 'history', 0, 'role') -> '/history/0/role'."""
    parts = location[1:] if location and location[0] == "body" else location
    return "".join(f"/{part}" for part in parts)


async def _validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
    return _response(
        problem(
            HTTPStatus.UNPROCESSABLE_CONTENT,
            type=VALIDATION_ERROR,
            title="The request is not valid",
            detail=f"{len(error.errors())} field(s) failed validation.",
            instance=request.url.path,
            errors=[
                {"pointer": _pointer(item["loc"]), "detail": item["msg"]}
                for item in error.errors()
            ],
        )
    )


async def _http_error(request: Request, error: StarletteHTTPException) -> JSONResponse:
    detail = error.detail if isinstance(error.detail, str) else None
    # When the detail only repeats the reason phrase it adds nothing to the title.
    if detail == HTTPStatus(error.status_code).phrase:
        detail = None
    return _response(
        problem(error.status_code, detail=detail, instance=request.url.path),
        headers=error.headers,
    )


async def _llm_error(request: Request, error: LLMServiceError) -> JSONResponse:
    log.error("llm_provider_error", path=request.url.path, error=str(error))
    return _response(llm_provider_problem(error, request.url.path))


async def _budget_error(request: Request, error: BudgetExceededError) -> JSONResponse:
    # Already logged where the budget is checked.
    return _response(
        budget_exceeded_problem(error, request.url.path),
        headers={"Retry-After": str(seconds_until_reset())},
    )


async def _refused(request: Request, error: Exception) -> JSONResponse:
    """What the client can put right. The guardrails have already logged theirs."""
    return _response(SERVICE_PROBLEMS[type(error)](error, request.url.path))


async def _unexpected_error(request: Request, error: Exception) -> JSONResponse:
    # The cause goes to the log, never to the client.
    log.error("unhandled_error", path=request.url.path, error_type=type(error).__name__)
    return _response(
        problem(
            HTTPStatus.INTERNAL_SERVER_ERROR,
            detail="Unexpected error. The cause has been logged.",
            instance=request.url.path,
        )
    )


def install_problem_handlers(app: FastAPI) -> None:
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(LLMServiceError, _llm_error)
    app.add_exception_handler(BudgetExceededError, _budget_error)
    for refusal in (GuardrailViolation, AttachmentError, SessionNotFoundError, SessionBusyError):
        app.add_exception_handler(refusal, _refused)
    app.add_exception_handler(Exception, _unexpected_error)


def _documented(description: str) -> dict[str, Any]:
    return {
        "description": description,
        "content": {PROBLEM_JSON: {"schema": ProblemDetails.model_json_schema()}},
    }


# For `APIRouter(responses=...)`, so the OpenAPI document shows the real error format.
PROBLEM_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: _documented("A guardrail refused the request, or its body is not JSON."),
    422: _documented("The request body is not valid."),
    429: _documented("The daily budget has been reached and the service is set to block."),
    502: _documented("The LLM provider failed or returned no usable estimation."),
}
# The same, for the endpoints of a conversation.
CONVERSATION_RESPONSES: dict[int | str, dict[str, Any]] = {
    404: _documented("The conversation does not exist: it expired or the service restarted."),
    409: _documented("The previous message of the conversation is still being answered."),
    413: _documented("An attachment is too large."),
    415: _documented("An attachment is neither a PDF nor a Word document."),
}
