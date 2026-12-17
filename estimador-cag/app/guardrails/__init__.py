"""What stands between a request and the model, and between the model and the answer.

Each guard has one of three policies:

- **refuse**: the request ends in a `GuardrailViolation` (injection, moderation);
- **filter**: the text or the estimation is changed and goes on (personal data,
  figures nobody should trust);
- **repair**: the model is asked again (`output.review`).
"""

from typing import Literal

Reason = Literal["prompt_injection", "moderation"]


class GuardrailViolation(Exception):
    """A request the service refuses to send to the model."""

    def __init__(self, reason: Reason, message: str) -> None:
        super().__init__(message)
        self.reason = reason
