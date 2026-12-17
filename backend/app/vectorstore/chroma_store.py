"""Persistent ChromaDB implementation of BaseVectorStore."""

import logging
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.embeddings.base import BaseEmbeddingProvider
from app.schemas.document import ChunkMetadata
from app.vectorstore.base import BaseVectorStore, VectorSearchResult

logger = logging.getLogger(__name__)


class ChromaVectorStore(BaseVectorStore):
    """Stores and queries dense chunk embeddings in a persistent ChromaDB collection."""

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str,
        embedding_provider: BaseEmbeddingProvider,
    ):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_provider = embedding_provider

        self._client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[ChunkMetadata]) -> int:
        if not chunks:
            return 0

        candidate_ids = [chunk.chunk_id for chunk in chunks]
        existing = self._collection.get(ids=candidate_ids, include=[])
        existing_ids = set(existing.get("ids") or [])

        new_chunks = [chunk for chunk in chunks if chunk.chunk_id not in existing_ids]
        if not new_chunks:
            logger.info("All %d chunks already present in ChromaDB; skipping duplicate insert.", len(chunks))
            return 0

        texts = [chunk.content for chunk in new_chunks]
        embeddings = self.embedding_provider.embed_documents(texts)

        metadatas: list[dict[str, Any]] = []
        for chunk in new_chunks:
            metadatas.append(
                {
                    "document_id": chunk.document_id,
                    "document_name": chunk.document_name,
                    "page_number": int(chunk.page_number),
                    "chunk_id": chunk.chunk_id,
                    "chunk_index": int(chunk.chunk_index),
                    "source": chunk.source,
                    "upload_timestamp": chunk.upload_timestamp,
                    "section_title": chunk.section_title or "",
                    "token_count": int(chunk.token_count),
                }
            )

        self._collection.add(
            ids=[chunk.chunk_id for chunk in new_chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        logger.info("Indexed %d new chunks into ChromaDB collection '%s'.", len(new_chunks), self.collection_name)
        return len(new_chunks)

    def similarity_search(
        self,
        query: str,
        top_k: int = 10,
        document_ids: list[str] | None = None,
    ) -> list[VectorSearchResult]:
        total = self._collection.count()
        if total == 0 or not query.strip():
            return []

        where_filter: dict[str, Any] | None = None
        if document_ids:
            if len(document_ids) == 1:
                where_filter = {"document_id": document_ids[0]}
            else:
                where_filter = {"document_id": {"$in": document_ids}}

        n_results = min(top_k, total)
        query_embedding = self.embedding_provider.embed_query(query)
        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[VectorSearchResult] = []
        for chunk_id, doc_text, meta, distance in zip(ids, docs, metas, distances):
            meta = meta or {}
            # Cosine distance in Chroma ranges [0, 2]; convert to similarity in [-1, 1]
            similarity = max(0.0, 1.0 - float(distance))
            results.append(
                VectorSearchResult(
                    chunk_id=chunk_id,
                    document_id=str(meta.get("document_id", "")),
                    document_name=str(meta.get("document_name", "")),
                    page_number=int(meta.get("page_number", 1)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    source=str(meta.get("source", "")),
                    content=doc_text,
                    upload_timestamp=str(meta.get("upload_timestamp", "")),
                    section_title=str(meta.get("section_title")) or None,
                    score=similarity,
                )
            )
        return results

    def delete_document(self, document_id: str) -> int:
        existing = self._collection.get(where={"document_id": document_id}, include=[])
        ids = existing.get("ids") or []
        if not ids:
            return 0
        self._collection.delete(ids=ids)
        logger.info("Deleted %d vectors for document_id=%s.", len(ids), document_id)
        return len(ids)

    def has_document(self, document_id: str) -> bool:
        existing = self._collection.get(where={"document_id": document_id}, limit=1, include=[])
        return bool(existing.get("ids"))

    def count(self) -> int:
        return int(self._collection.count())
