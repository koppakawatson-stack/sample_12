"""Pydantic schemas for query analytics, knowledge gaps, and system monitoring."""

from datetime import datetime

from pydantic import BaseModel, Field


class FrequentQueryItem(BaseModel):
    question: str
    count: int


class KnowledgeGapItem(BaseModel):
    question: str
    created_at: datetime


class AnalyticsResponse(BaseModel):
    total_documents: int
    total_chunks: int
    total_conversations: int
    total_queries: int
    unanswered_queries: int
    hallucination_blocks: int
    helpful_feedback_count: int
    unhelpful_feedback_count: int
    avg_retrieval_latency_ms: float
    avg_generation_latency_ms: float
    avg_total_latency_ms: float
    avg_tokens_per_query: float
    top_queries: list[FrequentQueryItem] = Field(default_factory=list)
    knowledge_gaps: list[KnowledgeGapItem] = Field(default_factory=list)
