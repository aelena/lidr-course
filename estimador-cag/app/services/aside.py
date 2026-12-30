"""Las preguntas pequeñas que rodean a una estimación: hechos, resumen y crítica.

Todas tienen la misma forma: un prompt versionado, un schema que rellenar y la misma
política ante un fallo. La estimación ya está escrita cuando se hacen, así que ninguna
puede echar a perder un turno: si el proveedor cae o lo que contesta no sirve, quien
pregunta recibe `None` y sigue con lo que tenía.

El módulo es borde impuro: llama al modelo, anota el gasto y deja rastro en el log.
"""

from typing import Any

import structlog
from pydantic import BaseModel, ValidationError

from app.prompts.loader import render_prompt
from app.services import llm_wrapper
from app.services.budget import record_spend
from app.services.llm_wrapper import LLMServiceError, completion_cost

log = structlog.get_logger()


def ask_aside[Answer: BaseModel](
    use_case: str,
    version: str,
    context: dict[str, Any],
    schema: type[Answer],
    *,
    model: str,
    max_tokens: int,
) -> tuple[Answer | None, float | None]:
    """Hacer una pregunta y leer la respuesta con su schema.

    Devuelve la respuesta, `None` si no se ha podido obtener una que valga, y lo que ha
    costado: 0 si el proveedor no contestó, y `None` si el modelo no tiene precio. Una
    respuesta que no se puede leer se paga igual.
    """
    system, user = render_prompt(use_case, version, context)
    cost = 0.0
    try:
        completion = llm_wrapper.complete(
            model, system, [{"role": "user", "content": user}],
            max_tokens=max_tokens, temperature=0, response_format=schema,
        )  # fmt: skip
        cost = completion_cost(completion, model)
        record_spend(cost, model=completion.model or model)
        return schema.model_validate_json(completion.text), cost
    except (LLMServiceError, ValidationError) as error:
        log.warning(f"{use_case}_failed", error_type=type(error).__name__, error=str(error))
        return None, cost
