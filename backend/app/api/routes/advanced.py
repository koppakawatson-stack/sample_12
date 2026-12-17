"""Advanced RAG routes: multi-document comparison and conflict analysis."""

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AppContainer, get_container, get_db_session
from app.schemas.advanced import CompareRequest, CompareResponse

router = APIRouter(prefix="/advanced", tags=["Advanced RAG"])


@router.post("/compare", response_model=CompareResponse)
async def compare_documents(
    payload: CompareRequest,
    container: AppContainer = Depends(get_container),
    session: AsyncSession = Depends(get_db_session),
) -> CompareResponse:
    return await container.advanced_service.compare_documents(
        session=session,
        topic=payload.topic,
        document_ids=payload.document_ids,
    )
