"""Session-scoped conversation memory with sliding-window context isolation."""

from datetime import datetime, timezone
import json
import uuid

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ConversationNotFoundError
from app.db.models import ConversationRecord, FeedbackRecord, MessageRecord
from app.schemas.chat import (
    Citation,
    ConversationDetailOut,
    ConversationSummaryOut,
    MessageOut,
    PerformanceMetrics,
    VerificationSummary,
)


class ConversationMemoryService:
    """Manages persistent conversation sessions and turns in SQLite/PostgreSQL."""

    def __init__(self, max_history_turns: int = 6):
        self.max_history_turns = max_history_turns

    async def get_or_create_conversation(
        self,
        session: AsyncSession,
        conversation_id: str | None,
        initial_question: str,
    ) -> ConversationRecord:
        if conversation_id:
            existing = await session.get(ConversationRecord, conversation_id)
            if existing is not None:
                return existing

        new_id = conversation_id or uuid.uuid4().hex
        title = initial_question.strip().replace("\n", " ")[:72]
        if len(initial_question.strip()) > 72:
            title = f"{title}..."
        conv = ConversationRecord(id=new_id, title=title or "New Conversation")
        session.add(conv)
        await session.flush()
        return conv

    async def get_recent_history(
        self,
        session: AsyncSession,
        conversation_id: str,
    ) -> list[dict[str, str]]:
        """Return recent user/assistant turns strictly for query reference resolution."""
        stmt = (
            select(MessageRecord)
            .where(MessageRecord.conversation_id == conversation_id)
            .order_by(MessageRecord.created_at.desc())
            .limit(self.max_history_turns)
        )
        rows = (await session.execute(stmt)).scalars().all()
        rows = list(reversed(rows))
        return [{"role": row.role, "content": row.content} for row in rows]

    async def append_turn(
        self,
        session: AsyncSession,
        conversation: ConversationRecord,
        question: str,
        standalone_query: str,
        answer: str,
        citations: list[Citation],
        confidence: float,
        insufficient_evidence: bool,
        metrics: PerformanceMetrics,
        verification: VerificationSummary,
    ) -> tuple[MessageRecord, MessageRecord]:
        now = datetime.now(timezone.utc)
        user_msg = MessageRecord(
            id=uuid.uuid4().hex,
            conversation_id=conversation.id,
            role="user",
            content=question,
            standalone_query=standalone_query,
            created_at=now,
        )
        assistant_msg = MessageRecord(
            id=uuid.uuid4().hex,
            conversation_id=conversation.id,
            role="assistant",
            content=answer,
            standalone_query=standalone_query,
            citations_json=json.dumps([c.model_dump() for c in citations]),
            confidence=confidence,
            insufficient_evidence=insufficient_evidence,
            metrics_json=metrics.model_dump_json(),
            verification_json=verification.model_dump_json(),
            created_at=now,
        )
        conversation.updated_at = now
        session.add(user_msg)
        session.add(assistant_msg)
        await session.flush()
        return user_msg, assistant_msg

    async def list_conversations(self, session: AsyncSession) -> list[ConversationSummaryOut]:
        stmt = (
            select(
                ConversationRecord,
                func.count(MessageRecord.id).label("msg_count"),
            )
            .outerjoin(MessageRecord, MessageRecord.conversation_id == ConversationRecord.id)
            .group_by(ConversationRecord.id)
            .order_by(ConversationRecord.updated_at.desc())
        )
        rows = (await session.execute(stmt)).all()
        return [
            ConversationSummaryOut(
                id=conv.id,
                title=conv.title,
                message_count=int(msg_count or 0),
                created_at=conv.created_at,
                updated_at=conv.updated_at,
            )
            for conv, msg_count in rows
        ]

    async def get_conversation_detail(
        self,
        session: AsyncSession,
        conversation_id: str,
    ) -> ConversationDetailOut:
        conv = await session.get(ConversationRecord, conversation_id)
        if conv is None:
            raise ConversationNotFoundError(conversation_id)

        stmt = (
            select(MessageRecord, FeedbackRecord.rating)
            .outerjoin(FeedbackRecord, FeedbackRecord.message_id == MessageRecord.id)
            .where(MessageRecord.conversation_id == conversation_id)
            .order_by(MessageRecord.created_at.asc())
        )
        rows = (await session.execute(stmt)).all()
        messages: list[MessageOut] = []
        for msg, rating in rows:
            citations = (
                [Citation.model_validate(item) for item in json.loads(msg.citations_json)]
                if msg.citations_json
                else []
            )
            metrics = (
                PerformanceMetrics.model_validate_json(msg.metrics_json)
                if msg.metrics_json
                else None
            )
            verification = (
                VerificationSummary.model_validate_json(msg.verification_json)
                if msg.verification_json
                else None
            )
            messages.append(
                MessageOut(
                    id=msg.id,
                    role=msg.role,  # type: ignore[arg-type]
                    content=msg.content,
                    citations=citations,
                    confidence=msg.confidence,
                    insufficient_evidence=msg.insufficient_evidence,
                    metrics=metrics,
                    verification=verification,
                    feedback_rating=rating,  # type: ignore[arg-type]
                    created_at=msg.created_at,
                )
            )

        return ConversationDetailOut(
            id=conv.id,
            title=conv.title,
            messages=messages,
            created_at=conv.created_at,
            updated_at=conv.updated_at,
        )

    async def delete_conversation(self, session: AsyncSession, conversation_id: str) -> None:
        conv = await session.get(ConversationRecord, conversation_id)
        if conv is None:
            raise ConversationNotFoundError(conversation_id)
        await session.execute(
            delete(ConversationRecord).where(ConversationRecord.id == conversation_id)
        )

    async def record_feedback(
        self,
        session: AsyncSession,
        message_id: str,
        rating: str,
        comment: str | None = None,
    ) -> None:
        msg = await session.get(MessageRecord, message_id)
        if msg is None:
            raise ConversationNotFoundError(message_id)

        stmt = select(FeedbackRecord).where(FeedbackRecord.message_id == message_id)
        existing = (await session.execute(stmt)).scalar_one_or_none()
        if existing is not None:
            existing.rating = rating
            existing.comment = comment
        else:
            session.add(
                FeedbackRecord(
                    id=uuid.uuid4().hex,
                    message_id=message_id,
                    rating=rating,
                    comment=comment,
                )
            )
        await session.flush()
