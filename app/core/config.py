"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings backed by `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="Autonomous Research Agent")
    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")

    # PostgreSQL + pgvector
    postgres_user: str = Field(default="postgres")
    postgres_password: str = Field(default="postgres")
    postgres_db: str = Field(default="research_agent")
    postgres_host: str = Field(default="db")
    postgres_port: int = Field(default=5432)
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@db:5432/research_agent"
    )

    # Gemini LLM API
    gemini_api_key: str = Field(default="")
    llm_model: str = Field(default="gemini-2.5-flash")
    embedding_model: str = Field(default="models/gemini-embedding-001")
    embedding_dimensions: int = Field(default=768)

    # Search API
    tavily_api_key: str = Field(default="")

    # Agent Limits
    max_subtasks: int = Field(default=6, ge=1, le=12)
    max_search_results_per_subtask: int = Field(default=5, ge=1, le=10)
    max_verification_followups: int = Field(default=1, ge=0, le=3)

    @property
    def sync_database_url(self) -> str:
        """Return a psycopg-compatible synchronous connection URI."""
        return self.database_url.replace("postgresql+asyncpg://", "postgresql://")


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
