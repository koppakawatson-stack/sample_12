"""Source document page preview route for clickable citation navigation."""

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AppContainer, get_container, get_db_session
from app.schemas.document import DocumentPageResponse

router = APIRouter(prefix="/sources", tags=["Sources"])


@router.get("/{document_id}/pages/{page_number}", response_model=DocumentPageResponse)
async def get_source_page(
    document_id: str,
    page_number: int,
    container: AppContainer = Depends(get_container),
    session: AsyncSession = Depends(get_db_session),
) -> DocumentPageResponse:
    return await container.document_service.get_page_preview(
        session=session,
        document_id=document_id,
        page_number=page_number,
    )
