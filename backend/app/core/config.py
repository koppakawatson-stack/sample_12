"""Typed, validated application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for the Enterprise Autonomous Knowledge Assistant."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    app_name: str = Field(default="Enterprise Knowledge Assistant", min_length=1, max_length=120)
    app_env: Literal["development", "staging", "production", "test"] = "development"
    app_version: str = "1.0.0"
    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    api_prefix: str = "/api"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://localhost:3000"]
    )

    # --- Storage & Database ---
    data_dir: Path = Path("./data")
    upload_dir: Path = Path("./data/uploads")
    chroma_persist_dir: Path = Path("./data/chroma_db")
    chroma_collection_name: str = Field(default="enterprise_documents", min_length=3, max_length=63)
    database_url: str = "sqlite+aiosqlite:///./data/assistant.db"

    # --- Upload Limits & Security ---
    max_file_size_mb: int = Field(default=25, ge=1, le=200)
    max_files_per_upload: int = Field(default=10, ge=1, le=50)
    rate_limit_requests_per_minute: int = Field(default=60, ge=5, le=1000)
    enable_ocr_fallback: bool = False

    # --- LLM Provider Configuration ---
    llm_provider: Literal["gemini", "openai"] = "gemini"
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-2.5-flash"
    openai_api_key: SecretStr = SecretStr("")
    openai_model: str = "gpt-4o-mini"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=1500, ge=128, le=8192)
    llm_timeout_seconds: int = Field(default=45, ge=5, le=180)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    # --- Embeddings & Reranking ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    enable_reranker: bool = True

    # --- Chunking Parameters ---
    chunk_size_tokens: int = Field(default=450, ge=100, le=2000)
    chunk_overlap_tokens: int = Field(default=75, ge=0, le=500)
    min_chunk_chars: int = Field(default=40, ge=10, le=500)

    # --- Retrieval & Verification Thresholds ---
    dense_top_k: int = Field(default=12, ge=1, le=50)
    bm25_top_k: int = Field(default=12, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1, le=200)
    hybrid_top_k: int = Field(default=10, ge=1, le=30)
    rerank_top_k: int = Field(default=5, ge=1, le=20)
    max_context_tokens: int = Field(default=3000, ge=500, le=16000)
    min_rerank_score: float = Field(default=-2.5, ge=-20.0, le=20.0)
    min_rrf_score: float = Field(default=0.008, ge=0.0, le=1.0)
    min_grounding_score: float = Field(default=0.35, ge=0.0, le=1.0)
    enable_llm_hallucination_check: bool = True

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        """Parse comma-separated CORS origins from env strings."""
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("api_prefix")
    @classmethod
    def normalize_api_prefix(cls, value: str) -> str:
        """Ensure API prefix begins with a slash and has no trailing slash."""
        cleaned = value.strip()
        if not cleaned.startswith("/"):
            cleaned = f"/{cleaned}"
        return cleaned.rstrip("/") or "/api"

    @model_validator(mode="after")
    def validate_chunk_parameters(self) -> "Settings":
        """Ensure chunk overlap is strictly smaller than chunk size."""
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError(
                "chunk_overlap_tokens must be strictly less than chunk_size_tokens"
            )
        return self

    @property
    def max_file_size_bytes(self) -> int:
        """Maximum allowed upload size in bytes."""
        return self.max_file_size_mb * 1024 * 1024

    def get_active_api_key(self) -> str:
        """Return the configured secret API key for the active LLM provider."""
        if self.llm_provider == "gemini":
            return self.gemini_api_key.get_secret_value().strip()
        return self.openai_api_key.get_secret_value().strip()

    def is_llm_configured(self) -> bool:
        """Return True if the active LLM provider has a non-empty API key."""
        return bool(self.get_active_api_key())

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
