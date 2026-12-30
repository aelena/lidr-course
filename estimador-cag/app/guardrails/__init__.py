"""Lo que se interpone entre la petición y el modelo, y entre el modelo y la respuesta.

Cada guardrail sigue una de tres políticas:

- **rechazar**: la petición termina en una `GuardrailViolation` (inyección, moderación);
- **filtrar**: el texto o la estimación se modifica y sigue adelante (datos
  personales, cifras de las que nadie debería fiarse);
- **reparar**: se vuelve a preguntar al modelo (`output.review`).
"""

from typing import Literal

Reason = Literal["prompt_injection", "moderation"]


class GuardrailViolation(Exception):
    """Una petición que el servicio se niega a enviar al modelo.

    `reason` dice qué guardrail la rechazó, para que la API lo devuelva como dato.
    """

    def __init__(self, reason: Reason, message: str) -> None:
        super().__init__(message)
        self.reason = reason
