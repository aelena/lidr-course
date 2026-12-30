"""Las respuestas de error como Problem Details (RFC 9457), `application/problem+json`.

Todos los errores que devuelve la API tienen la misma forma, vengan de la
validación de la petición, de un error HTTP del framework, del proveedor del LLM
o de un fallo del código.

Las funciones `*problem` son puras: convierten un error en el cuerpo de la
respuesta. Los efectos quedan en los manejadores, que anotan en el log los fallos
del servicio, y en
`install_problem_handlers`, que los registra en la aplicación.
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

# Tipos de problema de esta API. Identifican la clase de problema; no son enlaces.
VALIDATION_ERROR = "urn:estimador-cag:problem:validation-error"
LLM_PROVIDER_ERROR = "urn:estimador-cag:problem:llm-provider-error"
GUARDRAIL_VIOLATION = "urn:estimador-cag:problem:guardrail-violation"
BUDGET_EXCEEDED = "urn:estimador-cag:problem:budget-exceeded"
ATTACHMENT_REJECTED = "urn:estimador-cag:problem:attachment-rejected"
SESSION_NOT_FOUND = "urn:estimador-cag:problem:session-not-found"
SESSION_BUSY = "urn:estimador-cag:problem:session-busy"
GENERIC = "about:blank"  # RFC 9457: el problema no significa nada más que su código HTTP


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
    """Construir el cuerpo de un error; sin título, se usa la frase estándar del código HTTP."""
    return ProblemDetails(
        type=type,
        title=title or HTTPStatus(status).phrase,
        status=status,
        detail=detail,
        instance=instance,
        **extensions,
    ).model_dump(exclude_none=True)


def llm_provider_problem(error: LLMServiceError, instance: str | None = None) -> dict[str, Any]:
    """El proveedor ha fallado o no ha respondido nada utilizable: un error ajeno, de ahí el 502."""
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
    """El presupuesto del día está gastado.

    El cliente tiene que esperar al siguiente día UTC, de ahí el 429.
    """
    return problem(
        HTTPStatus.TOO_MANY_REQUESTS,
        type=BUDGET_EXCEEDED,
        title="The daily budget has been reached",
        detail=f"{error} No more calls to the model until 00:00 UTC.",
        instance=instance,
    )


def guardrail_problem(error: GuardrailViolation, instance: str | None = None) -> dict[str, Any]:
    """La petición está bien formada, pero el servicio no la va a enviar al modelo.

    De ahí el 400.
    """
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
    """Un archivo que el servicio no puede usar: de otro tipo, muy grande o sin nada que leer.

    El tipo no admitido es un 415, el tamaño un 413 y todo lo demás un 422.
    """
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
    """La conversación no existe, de ahí el 404.

    Las conversaciones viven en memoria, así que un cliente tiene que estar preparado
    para empezar otra.
    """
    return problem(
        HTTPStatus.NOT_FOUND,
        type=SESSION_NOT_FOUND,
        title="The conversation does not exist",
        detail=str(error),
        instance=instance,
    )


def session_busy_problem(error: SessionBusyError, instance: str | None = None) -> dict[str, Any]:
    """Los turnos van de uno en uno: el que llega durante otro recibe un 409."""
    return problem(
        HTTPStatus.CONFLICT,
        type=SESSION_BUSY,
        title="The conversation is busy",
        detail=str(error),
        instance=instance,
    )


# Los fallos propios del servicio, para quien tenga que informar de uno sin una respuesta HTTP.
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
    # Un detalle que solo repite la frase estándar no añade nada al título.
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
    # Ya está en el log: se escribe donde se comprueba el presupuesto.
    return _response(
        budget_exceeded_problem(error, request.url.path),
        headers={"Retry-After": str(seconds_until_reset())},
    )


async def _refused(request: Request, error: Exception) -> JSONResponse:
    """Lo que el cliente puede corregir. Los guardrails ya han dejado lo suyo en el log."""
    return _response(SERVICE_PROBLEMS[type(error)](error, request.url.path))


async def _unexpected_error(request: Request, error: Exception) -> JSONResponse:
    # La causa va al log, nunca al cliente.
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


# Para `APIRouter(responses=...)`: así el documento OpenAPI enseña el formato real de los errores.
PROBLEM_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: _documented("A guardrail refused the request, or its body is not JSON."),
    422: _documented("The request body is not valid."),
    429: _documented("The daily budget has been reached and the service is set to block."),
    502: _documented("The LLM provider failed or returned no usable estimation."),
}
# Lo mismo, para los endpoints de una conversación.
CONVERSATION_RESPONSES: dict[int | str, dict[str, Any]] = {
    404: _documented("The conversation does not exist: it expired or the service restarted."),
    409: _documented("The previous message of the conversation is still being answered."),
    413: _documented("An attachment is too large."),
    415: _documented("An attachment is neither a PDF nor a Word document."),
}
