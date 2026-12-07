"""Async SQLAlchemy engine, session factory, and database lifecycle helpers."""

from collections.abc import AsyncGenerator
import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

engine = create_async_engine(
    settings.database_url,
    echo=settings.app_env == "development" and settings.log_level == "DEBUG",
    pool_pre_ping=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async database session for FastAPI dependencies."""
    async with AsyncSessionLocal() as session:
        yield session


async def init_db() -> None:
    """Enable pgvector extension, create tables, and initialize LangGraph checkpointer."""
    # Import models so SQLAlchemy registers all tables on Base.metadata
    import app.db.models  # noqa: F401
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)

    # Run checkpointer migrations outside any open SQLAlchemy transaction
    # so CREATE INDEX CONCURRENTLY cannot deadlock on virtualxid locks.
    async with AsyncPostgresSaver.from_conn_string(
        settings.sync_database_url
    ) as checkpointer:
        await checkpointer.setup()
    logger.info("Database initialized successfully.")


async def check_db_health() -> bool:
    """Return True if the database is reachable and responds to a simple query."""
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.warning("Database health check failed: %s", exc)
        return False
