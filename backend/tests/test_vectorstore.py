"""Unit tests for embedding abstraction and persistent ChromaDB vector store."""

import hashlib
import math

from app.embeddings.base import BaseEmbeddingProvider
from app.schemas.document import ChunkMetadata
from app.vectorstore.chroma_store import ChromaVectorStore


class DeterministicTestEmbeddingProvider(BaseEmbeddingProvider):
    """Fast, offline deterministic bag-of-trigrams embedding provider for unit tests."""

    def __init__(self, dim: int = 64):
        self._dim = dim

    @property
    def model_name(self) -> str:
        return "deterministic-test-embedder"

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = text.lower().split()
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "little") % self._dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed(query)


def _sample_chunk(doc_id: str, doc_name: str, idx: int, page: int, text: str) -> ChunkMetadata:
    return ChunkMetadata(
        document_id=doc_id,
        document_name=doc_name,
        page_number=page,
        chunk_id=f"{doc_id}_p{page}_c{idx:04d}",
        chunk_index=idx,
        source=doc_name,
        content=text,
        upload_timestamp="2026-12-16T00:00:00+00:00",
        section_title="Architecture",
        token_count=len(text.split()),
    )


def test_chroma_add_dedup_filter_persist_and_delete(tmp_path):
    persist_dir = tmp_path / "chroma"
    embedder = DeterministicTestEmbeddingProvider()
    store = ChromaVectorStore(persist_dir, "test_docs", embedder)

    doc1_chunks = [
        _sample_chunk("doc1", "rag_guide.pdf", 0, 1, "ChromaDB stores dense vector embeddings persistently."),
        _sample_chunk("doc1", "rag_guide.pdf", 1, 2, "Cross-encoder reranking scores query passage pairs."),
    ]
    doc2_chunks = [
        _sample_chunk("doc2", "security.pdf", 0, 1, "Prompt injection defense treats PDF text as untrusted data."),
    ]

    assert store.add_chunks(doc1_chunks) == 2
    # Re-adding identical chunks must be prevented
    assert store.add_chunks(doc1_chunks) == 0
    # Incremental ingestion of second document
    assert store.add_chunks(doc2_chunks) == 1
    assert store.count() == 3

    # Filtered search scoped to doc2
    filtered = store.similarity_search("vector embeddings", top_k=5, document_ids=["doc2"])
    assert len(filtered) == 1
    assert filtered[0].document_id == "doc2"

    # Persistence check: re-open PersistentClient at same directory
    reopened = ChromaVectorStore(persist_dir, "test_docs", embedder)
    assert reopened.count() == 3
    assert reopened.has_document("doc1") is True

    # Delete doc1 and verify doc2 remains intact
    deleted = reopened.delete_document("doc1")
    assert deleted == 2
    assert reopened.has_document("doc1") is False
    assert reopened.count() == 1
