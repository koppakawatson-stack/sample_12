"""Unit tests for query rewriting, BM25 + dense RRF hybrid retrieval, reranking, and gating."""

from app.retrieval.bm25_index import BM25Index
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.query_processor import QueryProcessor
from app.retrieval.relevance import RelevanceValidator
from app.retrieval.reranker import BaseReranker, RerankedPassage, deduplicate_passages
from app.schemas.document import ChunkMetadata
from app.vectorstore.chroma_store import ChromaVectorStore
from tests.test_vectorstore import DeterministicTestEmbeddingProvider


class KeywordMockReranker(BaseReranker):
    """Fast deterministic cross-encoder stand-in ignoring common stopwords."""

    _STOP = {"the", "is", "are", "was", "were", "what", "how", "does", "for", "and", "with", "on", "in", "of", "to", "a", "an"}

    def rerank(self, query, candidates, top_k=5, min_score=-2.5):
        q_terms = {t for t in query.lower().strip("?.,!").split() if t not in self._STOP and len(t) > 2}
        results = []
        for cand in candidates:
            c_terms = set(cand.content.lower().strip("?.,!").split())
            overlap = len(q_terms & c_terms)
            score = float(overlap) * 1.5 if overlap > 0 else -4.0
            if score >= min_score:
                results.append(RerankedPassage(candidate=cand, rerank_score=score))
        results.sort(key=lambda r: r.rerank_score, reverse=True)
        return deduplicate_passages(results)[:top_k]


def _make_chunk(doc_id: str, doc_name: str, page: int, idx: int, content: str) -> ChunkMetadata:
    return ChunkMetadata(
        document_id=doc_id,
        document_name=doc_name,
        page_number=page,
        chunk_id=f"{doc_id}_p{page}_c{idx:04d}",
        chunk_index=idx,
        source=doc_name,
        content=content,
        upload_timestamp="2026-12-16T00:00:00+00:00",
        token_count=len(content.split()),
    )


def test_query_processor_rewrites_followup_queries():
    processor = QueryProcessor()
    history = [
        {"role": "user", "content": "What vector database does the system use?"},
        {"role": "assistant", "content": "It uses ChromaDB for persistent storage."},
    ]

    standalone = processor.process("What is the retrieval pipeline?", history=history)
    assert standalone.was_rewritten is False

    followup = processor.process("Explain that further", history=history)
    assert followup.has_conversational_reference is True
    assert followup.was_rewritten is True
    assert "vector database" in followup.standalone_query.lower()

    second_doc = processor.process(
        "What about the second document?",
        history=history,
        document_names=["arch.pdf", "security.pdf"],
    )
    assert "security.pdf" in second_doc.standalone_query


def test_hybrid_rrf_rerank_context_and_relevance(tmp_path):
    embedder = DeterministicTestEmbeddingProvider()
    vector_store = ChromaVectorStore(tmp_path / "chroma", "retrieval_test", embedder)
    bm25 = BM25Index()

    chunks = [
        _make_chunk("d1", "arch.pdf", 1, 0, "ChromaDB stores persistent dense vector embeddings for hybrid retrieval."),
        _make_chunk("d1", "arch.pdf", 2, 1, "Reciprocal Rank Fusion merges BM25 keyword scores with dense vector similarity."),
        _make_chunk("d2", "sec.pdf", 1, 0, "Prompt injection defenses wrap document chunks as untrusted data blocks."),
        _make_chunk("d2", "sec.pdf", 2, 1, "Rate limiting protects FastAPI endpoints against excessive requests."),
    ]
    vector_store.add_chunks(chunks)
    bm25.add_chunks(chunks)

    retriever = HybridRetriever(vector_store=vector_store, bm25_index=bm25, rrf_k=60)
    reranker = KeywordMockReranker()
    context_builder = ContextBuilder(max_context_tokens=500)
    validator = RelevanceValidator(min_rrf_score=0.008, min_rerank_score=-2.5, reranker_enabled=True)

    # 1. Relevant query across multiple docs
    candidates = retriever.retrieve("How does Reciprocal Rank Fusion work with ChromaDB?", hybrid_top_k=4)
    assert len(candidates) >= 2
    reranked = reranker.rerank("How does Reciprocal Rank Fusion work with ChromaDB?", candidates, top_k=3)
    assessment = validator.assess("How does Reciprocal Rank Fusion work with ChromaDB?", reranked)
    assert assessment.is_relevant is True

    assembled = context_builder.build(reranked)
    assert "<retrieved_evidence untrusted=\"true\">" in assembled.formatted_context
    assert assembled.total_tokens <= 500
    assert len(assembled.included_passages) >= 1

    # 2. Irrelevant query rejected by reranker + relevance gate
    irrel_candidates = retriever.retrieve("quantum banana recipe baking temperature", hybrid_top_k=4)
    irrel_reranked = reranker.rerank("quantum banana recipe baking temperature", irrel_candidates, top_k=3, min_score=-1.0)
    irrel_assessment = validator.assess("quantum banana recipe baking temperature", irrel_reranked)
    assert irrel_assessment.is_relevant is False
