"""Abstract vector store interface decoupling retrieval from the storage backend."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.schemas.document import ChunkMetadata


@dataclass(slots=True)
class VectorSearchResult:
    """Single passage returned from dense vector similarity search."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    chunk_index: int
    source: str
    content: str
    upload_timestamp: str
    section_title: str | None
    score: float


class BaseVectorStore(ABC):
    """Abstract interface for persistent vector storage and document-scoped search."""

    @abstractmethod
    def add_chunks(self, chunks: list[ChunkMetadata]) -> int:
        """Persist chunks and their embeddings, preventing duplicate ingestion.

        Returns the number of newly inserted chunks.
        """

    @abstractmethod
    def similarity_search(
        self,
        query: str,
        top_k: int = 10,
        document_ids: list[str] | None = None,
    ) -> list[VectorSearchResult]:
        """Retrieve top-k chunks ordered by descending similarity score."""

    @abstractmethod
    def delete_document(self, document_id: str) -> int:
        """Delete all vectors belonging to document_id. Returns count deleted."""

    @abstractmethod
    def has_document(self, document_id: str) -> bool:
        """Check whether any chunks exist for document_id."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of stored chunk vectors."""
