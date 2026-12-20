
"""Centralised application configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import (
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Validated application settings."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        hide_input_in_errors=True,
    )

    # Google Gemini
    google_api_key: SecretStr
    gemini_model: str = "gemini-3.6-flash"
    gemini_temperature: float = Field(
        default=0.0, ge=0.0, le=2.0
    )
    gemini_timeout_seconds: int = Field(
        default=60, ge=1
    )
    gemini_max_retries: int = Field(
        default=2, ge=0, le=5
    )

    # Tavily
    tavily_api_key: SecretStr
    tavily_max_results: int = Field(
        default=5, ge=1, le=20
    )

    # Agent execution
    max_agent_steps: int = Field(
        default=10, ge=1, le=50
    )
    max_tool_calls: int = Field(
        default=15, ge=1, le=100
    )

    # RAG configuration
    embedding_model: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_dimension: int = Field(
        default=384, gt=0
    )
    chunk_size: int = Field(
        default=220, gt=0
    )
    chunk_overlap: int = Field(
        default=40, ge=0
    )
    retrieval_top_k: int = Field(
        default=3, ge=1, le=20
    )

    # Logging
    log_level: Literal[
        "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    ] = "INFO"

    langsmith_tracing: bool = False

    # Project paths
    documents_dir: Path = PROJECT_ROOT / "data" / "documents"

    benchmarks_dir: Path = PROJECT_ROOT / "data" / "benchmarks"

    chroma_db_dir: Path = (
        PROJECT_ROOT / "artifacts" / "chroma_db"
    )

    logs_dir: Path = (
        PROJECT_ROOT / "artifacts" / "logs"
    )

    evaluation_results_dir: Path = (
        PROJECT_ROOT / "artifacts" / "evaluation_results"
    )

    @field_validator(
        "google_api_key",
        "tavily_api_key",
    )
    @classmethod
    def validate_api_key(
        cls, value: SecretStr
    ) -> SecretStr:
        """Reject empty keys and template placeholders."""

        key = value.get_secret_value().strip()

        placeholders = {
            "your_google_api_key_here",
            "your_tavily_api_key_here",
            "your_actual_google_api_key",
            "your_actual_tavily_api_key",
        }

        if not key or key in placeholders:
            raise ValueError(
                "A valid API key must be configured in .env"
            )

        return SecretStr(key)

    @model_validator(mode="after")
    def validate_chunk_configuration(self) -> "Settings":
        """Ensure that chunk overlap is smaller than size."""

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "CHUNK_OVERLAP must be less than CHUNK_SIZE"
            )

        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache validated application settings."""

    return Settings()
