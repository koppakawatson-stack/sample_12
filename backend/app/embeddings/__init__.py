"""Embedding provider abstractions and implementations."""

from app.embeddings.base import BaseEmbeddingProvider
from app.embeddings.huggingface import HuggingFaceEmbeddingProvider

__all__ = ["BaseEmbeddingProvider", "HuggingFaceEmbeddingProvider"]
