import logging
from functools import lru_cache
from typing import Literal, Self

import structlog
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration, read from the environment and an optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    llm_provider: Literal["openai", "anthropic"] = "openai"
    llm_model: str = "gpt-4o-mini"
    # Model that answers when LLM_MODEL keeps failing, named as LiteLLM names it:
    # "gpt-4o", "anthropic/claude-haiku-4-5". None = no fallback.
    llm_fallback_model: str | None = None
    llm_timeout_seconds: float = Field(default=30, gt=0)
    llm_retries: int = Field(default=2, ge=0)
    # Times the model is asked to correct an answer that does not hold up.
    llm_repairs: int = Field(default=2, ge=0)
    # Moderation of what the user writes, with the OpenAI key. None = no moderation.
    moderation_model: str | None = "omni-moderation-latest"
    # Redis holds the answer cache and the daily spend. None = no cache, spend in memory.
    redis_url: str | None = None
    cache_ttl_seconds: int = Field(default=86_400, gt=0)
    # Answers also serve other wordings of the same project. "observe" looks and logs
    # what it would have served, but asks the model all the same. Needs Redis.
    semantic_cache: Literal["off", "observe", "on"] = "on"
    # Similarity from which two descriptions are worth comparing; it does not decide a hit.
    semantic_cache_threshold: float = Field(default=0.80, ge=0, le=1)
    embedding_model: str = "text-embedding-3-small"
    # Conversations: turns (message and answer) that travel in each call, and how long an
    # idle one is kept. They live in memory: a restart forgets them.
    max_turns: int = Field(default=6, ge=1)
    session_ttl_seconds: int = Field(default=7200, gt=0)
    # Model that writes down the facts of the project after each turn. None = LLM_MODEL.
    memory_model: str | None = None
    # "extract" reads the attachments here; "upload" sends PDFs to the provider's Files API.
    attachment_mode: Literal["extract", "upload"] = "extract"
    max_attachments: int = Field(default=5, ge=1)  # per conversation
    max_attachment_mb: int = Field(default=10, ge=1)
    max_attachment_chars: int = Field(default=60_000, ge=1)
    app_env: str = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "DEBUG"
    # Spending thresholds, global to the service; None switches a threshold off.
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
        mode="before",
    )
    @classmethod
    def blank_means_unset(cls, value: object) -> object:
        """`DAILY_BUDGET_USD=` in .env is the same as leaving the variable out."""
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
        """API key of the provider selected in LLM_PROVIDER."""
        return self.api_key_for(self.llm_provider)

    def api_key_for(self, provider: str) -> SecretStr | None:
        """API key of a provider; None for a provider the service has no key for."""
        return {"openai": self.openai_api_key, "anthropic": self.anthropic_api_key}.get(provider)


@lru_cache
def get_settings() -> Settings:
    return Settings()


def configure_logging() -> None:
    """Set up structlog: JSON in production, human-readable in development."""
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
        # Drops events below LOG_LEVEL before any processor runs.
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
    # Third-party libraries (uvicorn, httpx) still log through the standard library.
    logging.basicConfig(level=level)
    # LiteLLM announces every call at INFO; the wrapper already logs each one as `llm_call`.
    logging.getLogger("LiteLLM").setLevel(max(level, logging.WARNING))
