"""FastAPI application entrypoint."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI

from app.api.routes import router as research_router
from app.core.config import get_settings
from app.db.session import check_db_health, init_db

logger = logging.getLogger(__name__)
settings = get_settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize database tables on startup when PostgreSQL is reachable."""
    try:
        await init_db()
    except Exception as exc:
        logger.warning("Skipping DB auto-init on startup: %s", exc)
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(research_router)


@app.get("/health", tags=["system"])
async def health_check() -> dict[str, str]:
    """Liveness and database connectivity check."""
    db_ok = await check_db_health()
    return {
        "status": "ok" if db_ok else "degraded",
        "environment": settings.app_env,
        "database": "connected" if db_ok else "disconnected",
    }
