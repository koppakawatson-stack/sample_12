"""Query analytics, latency statistics, and knowledge gap tracking service."""

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    ConversationRecord,
    DocumentChunkRecord,
    DocumentRecord,
    FeedbackRecord,
    QueryMetricRecord,
)
from app.schemas.analytics import AnalyticsResponse, FrequentQueryItem, KnowledgeGapItem


class AnalyticsService:
    """Computes operational metrics, latency averages, and knowledge gaps."""

    async def get_analytics(self, session: AsyncSession) -> AnalyticsResponse:
        doc_count = int((await session.execute(select(func.count(DocumentRecord.id)))).scalar() or 0)
        chunk_count = int((await session.execute(select(func.count(DocumentChunkRecord.chunk_id)))).scalar() or 0)
        conv_count = int((await session.execute(select(func.count(ConversationRecord.id)))).scalar() or 0)
        query_count = int((await session.execute(select(func.count(QueryMetricRecord.id)))).scalar() or 0)

        unanswered = int(
            (
                await session.execute(
                    select(func.count(QueryMetricRecord.id)).where(
                        QueryMetricRecord.insufficient_evidence.is_(True)
                    )
                )
            ).scalar()
            or 0
        )
        hallucination_blocks = int(
            (
                await session.execute(
                    select(func.count(QueryMetricRecord.id)).where(
                        QueryMetricRecord.hallucination_flagged.is_(True)
                    )
                )
            ).scalar()
            or 0
        )

        helpful_count = int(
            (
                await session.execute(
                    select(func.count(FeedbackRecord.id)).where(FeedbackRecord.rating == "helpful")
                )
            ).scalar()
            or 0
        )
        unhelpful_count = int(
            (
                await session.execute(
                    select(func.count(FeedbackRecord.id)).where(FeedbackRecord.rating == "unhelpful")
                )
            ).scalar()
            or 0
        )

        avg_stmt = select(
            func.avg(QueryMetricRecord.retrieval_latency_ms),
            func.avg(QueryMetricRecord.generation_latency_ms),
            func.avg(QueryMetricRecord.total_latency_ms),
            func.avg(QueryMetricRecord.total_tokens),
        )
        avg_ret, avg_gen, avg_tot, avg_tok = (await session.execute(avg_stmt)).one()

        top_stmt = (
            select(QueryMetricRecord.question, func.count(QueryMetricRecord.id).label("cnt"))
            .group_by(QueryMetricRecord.question)
            .order_by(func.count(QueryMetricRecord.id).desc())
            .limit(8)
        )
        top_rows = (await session.execute(top_stmt)).all()

        gaps_stmt = (
            select(QueryMetricRecord.question, QueryMetricRecord.created_at)
            .where(QueryMetricRecord.insufficient_evidence.is_(True))
            .order_by(QueryMetricRecord.created_at.desc())
            .limit(10)
        )
        gap_rows = (await session.execute(gaps_stmt)).all()

        return AnalyticsResponse(
            total_documents=doc_count,
            total_chunks=chunk_count,
            total_conversations=conv_count,
            total_queries=query_count,
            unanswered_queries=unanswered,
            hallucination_blocks=hallucination_blocks,
            helpful_feedback_count=helpful_count,
            unhelpful_feedback_count=unhelpful_count,
            avg_retrieval_latency_ms=round(float(avg_ret or 0.0), 2),
            avg_generation_latency_ms=round(float(avg_gen or 0.0), 2),
            avg_total_latency_ms=round(float(avg_tot or 0.0), 2),
            avg_tokens_per_query=round(float(avg_tok or 0.0), 1),
            top_queries=[FrequentQueryItem(question=q, count=int(c)) for q, c in top_rows],
            knowledge_gaps=[KnowledgeGapItem(question=q, created_at=ts) for q, ts in gap_rows],
        )
