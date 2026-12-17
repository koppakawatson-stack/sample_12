"""Document upload, listing, summarization, and deletion routes."""

from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AppContainer, get_container, get_db_session
from app.core.exceptions import ValidationError
from app.schemas.advanced import SummarizeResponse
from app.schemas.document import (
    DocumentListResponse,
    DocumentOut,
    MultiDocumentUploadResponse,
)

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=MultiDocumentUploadResponse,
    status_code=status.HTTP_200_OK,
)
async def upload_documents(
    files: list[UploadFile] = File(...),
    container: AppContainer = Depends(get_container),
    session: AsyncSession = Depends(get_db_session),
) -> MultiDocumentUploadResponse:
    if not files:
        raise ValidationError("At least one PDF file must be uploaded.")
    if len(files) > container.settings.max_files_per_upload:
        raise ValidationError(
            f"Too many files in a single request (max {container.settings.max_files_per_upload}).",
            error_code="TOO_MANY_FILES",
        )

    payloads: list[tuple[str, str | None, bytes]] = []
    for item in files:
        raw = await item.read()
        payloads.append((item.filename or "document.pdf", item.content_type, raw))

    return await container.document_service.upload_files(session=session, files=payloads)


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    container: AppContainer = Depends(get_container),
    session: AsyncSession = Depends(get_db_session),
) -> DocumentListResponse:
    docs = await container.document_service.list_documents(session)
    return DocumentListResponse(total=len(docs), documents=docs)


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(
    document_id: str,
    container: AppContainer = Depends(get_container),
    session: AsyncSession = Depends(get_db_session),
) -> DocumentOut:
    return await container.document_service.get_document(session, document_id)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: str,
    container: AppContainer = Depends(get_container),
    session: AsyncSession = Depends(get_db_session),
) -> None:
    await container.document_service.delete_document(session, document_id)


@router.post("/{document_id}/summarize", response_model=SummarizeResponse)
async def summarize_document(
    document_id: str,
    force_refresh: bool = Query(default=False),
    container: AppContainer = Depends(get_container),
    session: AsyncSession = Depends(get_db_session),
) -> SummarizeResponse:
    return await container.advanced_service.summarize_document(
        session=session,
        document_id=document_id,
        force_refresh=force_refresh,
    )
