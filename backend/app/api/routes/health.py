"""System health and readiness route."""

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AppContainer, get_container, get_db_session
from app.db.models import DocumentRecord
from app.schemas.common import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    container: AppContainer = Depends(get_container),
    session: AsyncSession = Depends(get_db_session),
) -> HealthResponse:
    doc_count = int((await session.execute(select(func.count(DocumentRecord.id)))).scalar() or 0)
    return HealthResponse(
        status="ok",
        app_name=container.settings.app_name,
        version=container.settings.app_version,
        llm_provider=container.settings.llm_provider,
        llm_configured=container.llm_provider is not None,
        embedding_model=container.settings.embedding_model,
        reranker_enabled=container.settings.enable_reranker,
        document_count=doc_count,
        chunk_count=container.vector_store.count(),
    )
