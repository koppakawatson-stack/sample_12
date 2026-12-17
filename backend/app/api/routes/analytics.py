"""Analytics, monitoring, and knowledge gap metrics route."""

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AppContainer, get_container, get_db_session
from app.schemas.analytics import AnalyticsResponse

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("", response_model=AnalyticsResponse)
async def get_analytics(
    container: AppContainer = Depends(get_container),
    session: AsyncSession = Depends(get_db_session),
) -> AnalyticsResponse:
    return await container.analytics_service.get_analytics(session)
