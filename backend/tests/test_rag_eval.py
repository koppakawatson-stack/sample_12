"""Automated RAG evaluation test suite verifying precision, recall, faithfulness, relevance & citations."""

import pytest

from app.api.deps import build_app_container
from app.core.config import Settings
from app.evaluation.rag_eval import EvalCase, RAGEvaluator
from tests.test_api import ScriptedTestLLMProvider
from tests.test_ingestion import _build_pdf_bytes
from tests.test_retrieval import KeywordMockReranker
from tests.test_vectorstore import DeterministicTestEmbeddingProvider


@pytest.mark.asyncio
async def test_rag_evaluation_metrics_meet_quality_thresholds(tmp_path):
    settings = Settings(
        app_env="test",
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        chroma_persist_dir=tmp_path / "data" / "chroma_db",
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'eval.db').as_posix()}",
        enable_reranker=True,
        min_rerank_score=-2.5,
        min_rrf_score=0.008,
        min_grounding_score=0.25,
    )
    container = build_app_container(
        settings=settings,
        embedding_provider=DeterministicTestEmbeddingProvider(),
        reranker=KeywordMockReranker(),
        llm_provider=ScriptedTestLLMProvider(),
    )
    await container.db.init_models()

    pdf1 = _build_pdf_bytes(
        [
            [
                "1. RETRIEVAL ARCHITECTURE",
                "Hybrid search combines ChromaDB dense embeddings with BM25 keyword retrieval using Reciprocal Rank Fusion.",
                "Cross-Encoder reranking scores passages against the standalone user query.",
            ]
        ]
    )
    pdf2 = _build_pdf_bytes(
        [
            [
                "2. SECURITY GUARDRAILS",
                "Prompt injection defense isolates retrieved chunks inside untrusted data tags.",
                "Hallucination verification validates citations against actual chunk IDs and page numbers.",
            ]
        ]
    )

    try:
        async with container.db.session() as session:
            await container.document_service.upload_files(
                session,
                [
                    ("retrieval_arch.pdf", "application/pdf", pdf1),
                    ("security_guide.pdf", "application/pdf", pdf2),
                ],
            )
            evaluator = RAGEvaluator(
                hybrid_retriever=container.rag_service.hybrid_retriever,
                reranker=container.reranker,
                rag_service=container.rag_service,
            )
            cases = [
                EvalCase(
                    question="How does hybrid search combine ChromaDB and BM25?",
                    expected_keywords=["chromadb", "bm25", "fusion"],
                    expected_document="retrieval_arch.pdf",
                ),
                EvalCase(
                    question="How are prompt injection and hallucination verification handled?",
                    expected_keywords=["prompt", "injection", "citations"],
                    expected_document="security_guide.pdf",
                ),
                EvalCase(
                    question="What is the lunar orbital velocity of Jupiter moons?",
                    expected_keywords=[],
                    expected_unanswerable=True,
                ),
            ]
            summary, per_case = await evaluator.evaluate_suite(session, cases)

        assert summary.total_cases == 3
        assert summary.context_recall >= 0.8
        assert summary.faithfulness >= 0.5
        assert summary.citation_correctness == 1.0
        assert all(item.passed for item in per_case)
    finally:
        await container.db.close()
