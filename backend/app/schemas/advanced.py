"""Pydantic schemas for advanced RAG features: summarization, comparison, and evaluation."""

from pydantic import BaseModel, Field

from app.schemas.chat import Citation


class SummarizeResponse(BaseModel):
    document_id: str
    document_name: str
    summary: str
    page_count: int
    cached: bool = False


class CompareRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=1000)
    document_ids: list[str] = Field(min_length=2, max_length=10)


class CompareResponse(BaseModel):
    topic: str
    comparison: str
    citations: list[Citation] = Field(default_factory=list)
    conflicts_detected: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False


class RAGEvalSummary(BaseModel):
    total_cases: int
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevance: float
    citation_correctness: float
    avg_retrieval_latency_ms: float
