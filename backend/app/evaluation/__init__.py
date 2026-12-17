"""Automated RAG evaluation suite measuring precision, recall, faithfulness, relevance, citations, and latency."""

from app.evaluation.rag_eval import EvalCase, EvalCaseResult, RAGEvaluator

__all__ = ["EvalCase", "EvalCaseResult", "RAGEvaluator"]
