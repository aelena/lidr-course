import logging
from functools import lru_cache
from typing import Literal, Self

import structlog
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """La configuración de la aplicación, leída del entorno y de un archivo .env opcional."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    llm_provider: Literal["openai", "anthropic"] = "openai"
    llm_model: str = "gpt-4o-mini"
    # Modelo que responde cuando LLM_MODEL sigue fallando, con el nombre que le da LiteLLM:
    # "gpt-4o", "anthropic/claude-haiku-4-5". None = sin reserva.
    llm_fallback_model: str | None = None
    llm_timeout_seconds: float = Field(default=30, gt=0)
    llm_retries: int = Field(default=2, ge=0)
    # Veces que se pide al modelo corregir una respuesta que no se sostiene.
    llm_repairs: int = Field(default=2, ge=0)
    # Moderación de lo que escribe el usuario, con la clave de OpenAI. None = sin moderación.
    moderation_model: str | None = "omni-moderation-latest"
    # Redis guarda la cache de respuestas y el gasto diario. None = sin cache, gasto en memoria.
    redis_url: str | None = None
    cache_ttl_seconds: int = Field(default=86_400, gt=0)
    # Las respuestas sirven también para otras formas de describir el mismo proyecto. "observe"
    # busca y anota lo que habría servido, pero pregunta igualmente al modelo. Necesita Redis.
    semantic_cache: Literal["off", "observe", "on"] = "on"
    # Similitud desde la que merece la pena comparar dos descripciones; no decide un acierto.
    semantic_cache_threshold: float = Field(default=0.80, ge=0, le=1)
    embedding_model: str = "text-embedding-3-small"
    # Conversaciones: turnos (mensaje y respuesta) que viajan en cada llamada, y cuánto se
    # conserva una inactiva. Viven en memoria: un reinicio las olvida.
    max_turns: int = Field(default=6, ge=1)
    session_ttl_seconds: int = Field(default=7200, gt=0)
    # Modelo que anota los hechos del proyecto después de cada turno. None = LLM_MODEL.
    memory_model: str | None = None
    # Revisión crítica: el modelo que audita la estimación (None = LLM_MODEL) y cuántos
    # borradores se escriben como mucho antes de quedarse con el mejor.
    critic_model: str | None = None
    max_review_rounds: int = Field(default=3, ge=1, le=5)
    # "extract" lee aquí los adjuntos; "upload" envía los PDF a la Files API del proveedor.
    attachment_mode: Literal["extract", "upload"] = "extract"
    max_attachments: int = Field(default=5, ge=1)  # por conversación
    max_attachment_mb: int = Field(default=10, ge=1)
    max_attachment_chars: int = Field(default=60_000, ge=1)
    app_env: str = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "DEBUG"
    # Umbrales de gasto, globales para el servicio; None desactiva un umbral.
    daily_budget_usd: float | None = Field(default=None, ge=0)
    budget_action: Literal["block", "warn"] = "block"
    cost_alert_usd: float | None = Field(default=None, ge=0)

    @field_validator(
        "daily_budget_usd",
        "cost_alert_usd",
        "llm_fallback_model",
        "moderation_model",
        "redis_url",
        "memory_model",
        "critic_model",
        mode="before",
    )
    @classmethod
    def blank_means_unset(cls, value: object) -> object:
        """`DAILY_BUDGET_USD=` en .env equivale a no poner la variable."""
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def require_key_for_selected_provider(self) -> Self:
        key = self.llm_api_key
        if key is None or not key.get_secret_value().strip():
            raise ValueError(
                f"{self.llm_provider.upper()}_API_KEY is required when "
                f"LLM_PROVIDER={self.llm_provider}"
            )
        return self

    @property
    def llm_api_key(self) -> SecretStr | None:
        """La clave de API del proveedor elegido en `LLM_PROVIDER`."""
        return self.api_key_for(self.llm_provider)

    def api_key_for(self, provider: str) -> SecretStr | None:
        """La clave de API de un proveedor; `None` si el servicio no tiene clave para él."""
        return {"openai": self.openai_api_key, "anthropic": self.anthropic_api_key}.get(provider)


@lru_cache
def get_settings() -> Settings:
    return Settings()


def configure_logging() -> None:
    """Preparar structlog para todo el proceso: JSON en producción, texto legible en desarrollo."""
    settings = get_settings()
    level = logging.getLevelNamesMapping()[settings.log_level]

    if settings.app_env == "production":
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer()

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        # Descarta los eventos por debajo de LOG_LEVEL antes de ejecutar ningún procesador.
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
    # Las bibliotecas de terceros (uvicorn, httpx) siguen usando el logging estándar.
    logging.basicConfig(level=level)
    # LiteLLM anuncia cada llamada en INFO; el wrapper ya anota cada una como `llm_call`.
    logging.getLogger("LiteLLM").setLevel(max(level, logging.WARNING))
