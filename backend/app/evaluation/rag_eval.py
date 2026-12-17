"""RAG evaluation harness measuring Context Precision, Recall, Faithfulness, Relevance, Citations & Latency."""

from dataclasses import dataclass, field
import time

from sqlalchemy.ext.asyncio import AsyncSession

from app.retrieval.bm25_index import tokenize_for_bm25
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import BaseReranker
from app.schemas.advanced import RAGEvalSummary
from app.services.rag_service import RAGService


@dataclass(slots=True)
class EvalCase:
    """Single labeled evaluation test case."""

    question: str
    expected_keywords: list[str]
    expected_document: str | None = None
    expected_unanswerable: bool = False


@dataclass(slots=True)
class EvalCaseResult:
    """Computed metrics for one evaluation case."""

    question: str
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevance: float
    citation_correctness: float
    retrieval_latency_ms: float
    passed: bool


class RAGEvaluator:
    """Evaluates end-to-end retrieval + generation + verification quality."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: BaseReranker,
        rag_service: RAGService,
    ):
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.rag_service = rag_service

    async def evaluate_suite(
        self,
        session: AsyncSession,
        cases: list[EvalCase],
    ) -> tuple[RAGEvalSummary, list[EvalCaseResult]]:
        results: list[EvalCaseResult] = []

        for case in cases:
            t_start = time.perf_counter()
            candidates = self.hybrid_retriever.retrieve(case.question, hybrid_top_k=8)
            reranked = self.reranker.rerank(case.question, candidates, top_k=4)
            retrieval_ms = (time.perf_counter() - t_start) * 1000.0

            response = await self.rag_service.answer_question(
                session=session,
                question=case.question,
            )

            expected_kw = {k.lower() for k in case.expected_keywords}
            if case.expected_unanswerable:
                ctx_precision = 1.0 if response.insufficient_evidence else 0.0
                ctx_recall = 1.0 if response.insufficient_evidence else 0.0
                faithfulness = 1.0 if response.insufficient_evidence else 0.0
                ans_relevance = 1.0 if response.insufficient_evidence else 0.0
                cit_correctness = 1.0 if len(response.citations) == 0 else 0.0
            else:
                relevant_passages = 0
                matched_keywords: set[str] = set()
                for p in reranked:
                    p_tokens = set(tokenize_for_bm25(p.candidate.content))
                    hits = {kw for kw in expected_kw if kw in p_tokens or kw in p.candidate.content.lower()}
                    doc_match = (
                        case.expected_document is None
                        or p.candidate.document_name.lower() == case.expected_document.lower()
                    )
                    if hits and doc_match:
                        relevant_passages += 1
                    matched_keywords.update(hits)

                ctx_precision = relevant_passages / len(reranked) if reranked else 0.0
                ctx_recall = len(matched_keywords) / len(expected_kw) if expected_kw else 1.0
                faithfulness = (
                    response.verification.grounding_score
                    if not response.verification.hallucination_flagged
                    else 0.0
                )

                ans_lower = response.answer.lower()
                ans_hits = sum(1 for kw in expected_kw if kw in ans_lower)
                ans_relevance = ans_hits / len(expected_kw) if expected_kw else 1.0

                total_cits = response.verification.citations_verified + response.verification.citations_rejected
                cit_correctness = (
                    response.verification.citations_verified / total_cits
                    if total_cits > 0
                    else 0.0
                )

            passed = (
                (response.insufficient_evidence == case.expected_unanswerable)
                and faithfulness >= 0.35
                and cit_correctness >= 0.8
            )
            results.append(
                EvalCaseResult(
                    question=case.question,
                    context_precision=round(ctx_precision, 3),
                    context_recall=round(ctx_recall, 3),
                    faithfulness=round(faithfulness, 3),
                    answer_relevance=round(ans_relevance, 3),
                    citation_correctness=round(cit_correctness, 3),
                    retrieval_latency_ms=round(retrieval_ms, 2),
                    passed=passed,
                )
            )

        n = len(results) or 1
        summary = RAGEvalSummary(
            total_cases=len(results),
            context_precision=round(sum(r.context_precision for r in results) / n, 3),
            context_recall=round(sum(r.context_recall for r in results) / n, 3),
            faithfulness=round(sum(r.faithfulness for r in results) / n, 3),
            answer_relevance=round(sum(r.answer_relevance for r in results) / n, 3),
            citation_correctness=round(sum(r.citation_correctness for r in results) / n, 3),
            avg_retrieval_latency_ms=round(sum(r.retrieval_latency_ms for r in results) / n, 2),
        )
        return summary, results
