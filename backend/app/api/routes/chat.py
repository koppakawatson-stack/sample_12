"""Conversational RAG chat, streaming, history, and feedback routes."""

from fastapi import APIRouter, Depends, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AppContainer, get_container, get_db_session
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    ConversationDetailOut,
    ConversationSummaryOut,
    FeedbackRequest,
)

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("", response_model=ChatResponse)
async def chat_question(
    payload: ChatRequest,
    container: AppContainer = Depends(get_container),
    session: AsyncSession = Depends(get_db_session),
) -> ChatResponse:
    return await container.rag_service.answer_question(
        session=session,
        question=payload.question,
        conversation_id=payload.conversation_id,
        document_ids=payload.document_ids,
    )


@router.post("/stream")
async def stream_chat_question(
    payload: ChatRequest,
    container: AppContainer = Depends(get_container),
    session: AsyncSession = Depends(get_db_session),
) -> StreamingResponse:
    generator = container.rag_service.stream_answer(
        session=session,
        question=payload.question,
        conversation_id=payload.conversation_id,
        document_ids=payload.document_ids,
    )
    return StreamingResponse(generator, media_type="text/event-stream")


@router.get("/history", response_model=list[ConversationSummaryOut])
async def list_conversations(
    container: AppContainer = Depends(get_container),
    session: AsyncSession = Depends(get_db_session),
) -> list[ConversationSummaryOut]:
    return await container.memory_service.list_conversations(session)


@router.get("/{conversation_id}", response_model=ConversationDetailOut)
async def get_conversation(
    conversation_id: str,
    container: AppContainer = Depends(get_container),
    session: AsyncSession = Depends(get_db_session),
) -> ConversationDetailOut:
    return await container.memory_service.get_conversation_detail(session, conversation_id)


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(
    conversation_id: str,
    container: AppContainer = Depends(get_container),
    session: AsyncSession = Depends(get_db_session),
) -> None:
    await container.memory_service.delete_conversation(session, conversation_id)


@router.post("/messages/{message_id}/feedback", status_code=status.HTTP_204_NO_CONTENT)
async def submit_feedback(
    message_id: str,
    payload: FeedbackRequest,
    container: AppContainer = Depends(get_container),
    session: AsyncSession = Depends(get_db_session),
) -> None:
    await container.memory_service.record_feedback(
        session=session,
        message_id=message_id,
        rating=payload.rating,
        comment=payload.comment,
    )
