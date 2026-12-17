"""Multi-stage retrieval pipeline: query rewriting, hybrid search, RRF, reranking, and gating."""

from app.retrieval.bm25_index import BM25Index
from app.retrieval.context_builder import AssembledContext, ContextBuilder
from app.retrieval.hybrid_retriever import HybridCandidate, HybridRetriever
from app.retrieval.query_processor import ProcessedQuery, QueryProcessor
from app.retrieval.relevance import RelevanceAssessment, RelevanceValidator
from app.retrieval.reranker import BaseReranker, CrossEncoderReranker, RerankedPassage

__all__ = [
    "AssembledContext",
    "BM25Index",
    "BaseReranker",
    "ContextBuilder",
    "CrossEncoderReranker",
    "HybridCandidate",
    "HybridRetriever",
    "ProcessedQuery",
    "QueryProcessor",
    "RelevanceAssessment",
    "RelevanceValidator",
    "RerankedPassage",
]
