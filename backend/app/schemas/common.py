"""Shared Pydantic response schemas."""

from pydantic import BaseModel


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    detail: str | None = None


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    llm_provider: str
    llm_configured: bool
    embedding_model: str
    reranker_enabled: bool
    document_count: int
    chunk_count: int
