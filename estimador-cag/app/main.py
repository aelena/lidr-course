from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

from app.config import configure_logging, get_settings
from app.problems import install_problem_handlers
from app.routers import estimations, sessions


@asynccontextmanager
async def lifespan(app: FastAPI):
    """El ciclo de vida de la aplicación.

    Al arrancar configura el log y deja en él la configuración en uso; al parar, lo anota.
    """
    configure_logging()
    log = structlog.get_logger()
    settings = get_settings()
    log.info(
        "application_started",
        environment=settings.app_env,
        provider=settings.llm_provider,
        model=settings.llm_model,
        fallback_model=settings.llm_fallback_model,
        redis=settings.redis_url is not None,
    )
    yield
    log.info("application_shutdown")


app = FastAPI(
    title="Software Estimation CAG Service",
    description="AI-powered software estimation service using Cache Augmented Generation architecture",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)
install_problem_handlers(app)
app.include_router(estimations.router)
app.include_router(sessions.router)


@app.get("/health", tags=["health"], summary="Service status")
def health() -> dict[str, str]:
    settings = get_settings()
    return {
        "status": "ok",
        "environment": settings.app_env,
        "provider": settings.llm_provider,
        "model": settings.llm_model,
    }
