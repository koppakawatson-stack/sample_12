"""Pydantic v2 schemas for grounded RAG responses, citations, chat history, and latency metrics."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


SAFE_REFUSAL_MESSAGE = (
    "I couldn't find sufficient supporting information in the uploaded documents "
    "to answer this question reliably."
)


class Citation(BaseModel):
    document_id: str | None = None
    document_name: str
    page_number: int = Field(ge=1)
    chunk_id: str
    quoted_evidence: str = Field(min_length=1)


class StructuredRAGOutput(BaseModel):
    """Strict schema enforced on LLM generation output."""

    answer: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    citations: list[Citation] = Field(default_factory=list)
    insufficient_evidence: bool = False
    conflicts_detected: list[str] = Field(default_factory=list)

    @field_validator("answer")
    @classmethod
    def strip_answer(cls, value: str) -> str:
        return value.strip()


class PerformanceMetrics(BaseModel):
    retrieval_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    verification_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    retrieved_chunks_count: int = 0
    reranked_chunks_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class VerificationSummary(BaseModel):
    grounding_score: float = Field(default=0.0, ge=0.0, le=1.0)
    citations_verified: int = 0
    citations_rejected: int = 0
    hallucination_flagged: bool = False
    verification_notes: str | None = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    document_ids: list[str] | None = None


class ChatResponse(BaseModel):
    conversation_id: str
    message_id: str
    question: str
    standalone_query: str
    answer: str
    confidence: float
    citations: list[Citation]
    insufficient_evidence: bool
    conflicts_detected: list[str] = Field(default_factory=list)
    metrics: PerformanceMetrics
    verification: VerificationSummary


class MessageOut(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float | None = None
    insufficient_evidence: bool = False
    metrics: PerformanceMetrics | None = None
    verification: VerificationSummary | None = None
    feedback_rating: Literal["helpful", "unhelpful"] | None = None
    created_at: datetime


class ConversationSummaryOut(BaseModel):
    id: str
    title: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class ConversationDetailOut(BaseModel):
    id: str
    title: str
    messages: list[MessageOut]
    created_at: datetime
    updated_at: datetime


class FeedbackRequest(BaseModel):
    rating: Literal["helpful", "unhelpful"]
    comment: str | None = Field(default=None, max_length=500)
