"""Stage 2: Hybrid retrieval combining Dense ChromaDB search and BM25 via Reciprocal Rank Fusion."""

from dataclasses import dataclass

from app.retrieval.bm25_index import BM25Index
from app.vectorstore.base import BaseVectorStore


@dataclass(slots=True)
class HybridCandidate:
    """Fused candidate passage with dense, sparse, and RRF scores."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    chunk_index: int
    source: str
    content: str
    upload_timestamp: str
    section_title: str | None
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None


class HybridRetriever:
    """Combines dense semantic search and BM25 lexical search using Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        vector_store: BaseVectorStore,
        bm25_index: BM25Index,
        rrf_k: int = 60,
    ):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        dense_top_k: int = 12,
        bm25_top_k: int = 12,
        hybrid_top_k: int = 10,
        document_ids: list[str] | None = None,
    ) -> list[HybridCandidate]:
        """Run dense + sparse search and fuse rankings with RRF."""
        if not query.strip():
            return []

        dense_results = self.vector_store.similarity_search(
            query=query,
            top_k=dense_top_k,
            document_ids=document_ids,
        )
        bm25_results = self.bm25_index.search(
            query=query,
            top_k=bm25_top_k,
            document_ids=document_ids,
        )

        candidates: dict[str, HybridCandidate] = {}

        for rank, item in enumerate(dense_results, start=1):
            rrf_part = 1.0 / (self.rrf_k + rank)
            candidates[item.chunk_id] = HybridCandidate(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                document_name=item.document_name,
                page_number=item.page_number,
                chunk_index=item.chunk_index,
                source=item.source,
                content=item.content,
                upload_timestamp=item.upload_timestamp,
                section_title=item.section_title,
                dense_score=item.score,
                rrf_score=rrf_part,
                dense_rank=rank,
            )

        for rank, item in enumerate(bm25_results, start=1):
            rrf_part = 1.0 / (self.rrf_k + rank)
            chunk = item.chunk
            if chunk.chunk_id in candidates:
                existing = candidates[chunk.chunk_id]
                existing.bm25_score = item.score
                existing.bm25_rank = rank
                existing.rrf_score += rrf_part
            else:
                candidates[chunk.chunk_id] = HybridCandidate(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    source=chunk.source,
                    content=chunk.content,
                    upload_timestamp=chunk.upload_timestamp,
                    section_title=chunk.section_title,
                    bm25_score=item.score,
                    rrf_score=rrf_part,
                    bm25_rank=rank,
                )

        fused = sorted(
            candidates.values(),
            key=lambda c: (c.rrf_score, c.dense_score, c.bm25_score),
            reverse=True,
        )
        return fused[:hybrid_top_k]
