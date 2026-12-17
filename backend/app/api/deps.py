"""Application container and FastAPI dependency providers."""

from collections.abc import AsyncIterator
from dataclasses import dataclass

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.security import InMemoryRateLimiter
from app.db.database import DatabaseManager
from app.embeddings.base import BaseEmbeddingProvider
from app.embeddings.huggingface import HuggingFaceEmbeddingProvider
from app.ingestion.pipeline import IngestionPipeline
from app.llm.base import BaseLLMProvider
from app.llm.factory import create_llm_provider
from app.memory.conversation_memory import ConversationMemoryService
from app.retrieval.bm25_index import BM25Index
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.reranker import BaseReranker, CrossEncoderReranker
from app.services.advanced_rag import AdvancedRAGService
from app.services.analytics_service import AnalyticsService
from app.services.document_service import DocumentService
from app.services.rag_service import RAGService
from app.vectorstore.base import BaseVectorStore
from app.vectorstore.chroma_store import ChromaVectorStore


@dataclass
class AppContainer:
    """Holds initialized singleton services for the running FastAPI application."""

    settings: Settings
    db: DatabaseManager
    rate_limiter: InMemoryRateLimiter
    embedding_provider: BaseEmbeddingProvider
    vector_store: BaseVectorStore
    bm25_index: BM25Index
    reranker: BaseReranker
    llm_provider: BaseLLMProvider | None
    document_service: DocumentService
    memory_service: ConversationMemoryService
    rag_service: RAGService
    analytics_service: AnalyticsService
    advanced_service: AdvancedRAGService


def build_app_container(
    settings: Settings,
    embedding_provider: BaseEmbeddingProvider | None = None,
    reranker: BaseReranker | None = None,
    llm_provider: BaseLLMProvider | None = None,
) -> AppContainer:
    """Construct all application dependencies (supports dependency injection for tests)."""
    settings.ensure_directories()
    db = DatabaseManager(settings.database_url)
    rate_limiter = InMemoryRateLimiter(max_requests=settings.rate_limit_requests_per_minute)

    embedder = embedding_provider or HuggingFaceEmbeddingProvider(
        model_name=settings.embedding_model,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
    )
    vector_store = ChromaVectorStore(
        persist_directory=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        embedding_provider=embedder,
    )
    bm25_index = BM25Index()
    active_reranker = reranker or CrossEncoderReranker(
        model_name=settings.reranker_model,
        device=settings.embedding_device,
        enabled=settings.enable_reranker,
    )
    active_llm = llm_provider if llm_provider is not None else create_llm_provider(settings)

    ingestion_pipeline = IngestionPipeline(settings=settings)
    document_service = DocumentService(
        settings=settings,
        ingestion_pipeline=ingestion_pipeline,
        vector_store=vector_store,
        bm25_index=bm25_index,
    )
    hybrid_retriever = HybridRetriever(
        vector_store=vector_store,
        bm25_index=bm25_index,
        rrf_k=settings.rrf_k,
    )
    memory_service = ConversationMemoryService()
    rag_service = RAGService(
        settings=settings,
        hybrid_retriever=hybrid_retriever,
        reranker=active_reranker,
        llm_provider=active_llm,
        memory_service=memory_service,
    )
    analytics_service = AnalyticsService()
    advanced_service = AdvancedRAGService(
        settings=settings,
        hybrid_retriever=hybrid_retriever,
        reranker=active_reranker,
        llm_provider=active_llm,
    )

    return AppContainer(
        settings=settings,
        db=db,
        rate_limiter=rate_limiter,
        embedding_provider=embedder,
        vector_store=vector_store,
        bm25_index=bm25_index,
        reranker=active_reranker,
        llm_provider=active_llm,
        document_service=document_service,
        memory_service=memory_service,
        rag_service=rag_service,
        analytics_service=analytics_service,
        advanced_service=advanced_service,
    )


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    container: AppContainer = request.app.state.container
    async with container.db.session() as session:
        yield session
