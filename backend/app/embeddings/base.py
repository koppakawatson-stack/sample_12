"""Abstract base class for dense text embedding providers."""

from abc import ABC, abstractmethod


class BaseEmbeddingProvider(ABC):
    """Pluggable interface for generating dense vector embeddings."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the underlying embedding model."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Output vector dimensionality."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document passages."""

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
