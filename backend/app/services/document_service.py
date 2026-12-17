"""Document lifecycle service: upload, deduplication, storage, page preview, and deletion."""

from datetime import datetime, timezone
import logging
from pathlib import Path

import pymupdf
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import AssistantError, DocumentNotFoundError, DuplicateDocumentError
from app.db.models import DocumentChunkRecord, DocumentRecord
from app.ingestion.extractor import clean_extracted_text
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.bm25_index import BM25Index
from app.schemas.document import (
    ChunkMetadata,
    DocumentOut,
    DocumentPageResponse,
    DocumentUploadItemResult,
    MultiDocumentUploadResponse,
)
from app.vectorstore.base import BaseVectorStore

logger = logging.getLogger(__name__)


def _to_document_out(record: DocumentRecord) -> DocumentOut:
    return DocumentOut(
        id=record.id,
        filename=record.filename,
        file_hash=record.file_hash,
        file_size_bytes=record.file_size_bytes,
        page_count=record.page_count,
        chunk_count=record.chunk_count,
        status=record.status,  # type: ignore[arg-type]
        is_scanned=record.is_scanned,
        ocr_applied=record.ocr_applied,
        summary=record.summary,
        upload_timestamp=record.upload_timestamp,
    )


class DocumentService:
    """Coordinates PDF ingestion across SQLite metadata, ChromaDB vectors, and BM25 index."""

    def __init__(
        self,
        settings: Settings,
        ingestion_pipeline: IngestionPipeline,
        vector_store: BaseVectorStore,
        bm25_index: BM25Index,
    ):
        self.settings = settings
        self.ingestion_pipeline = ingestion_pipeline
        self.vector_store = vector_store
        self.bm25_index = bm25_index

    async def sync_bm25_from_db(self, session: AsyncSession) -> int:
        """Load persisted document chunks into the in-memory BM25 index on startup."""
        rows = (await session.execute(select(DocumentChunkRecord))).scalars().all()
        chunks = [
            ChunkMetadata(
                document_id=r.document_id,
                document_name=r.document_name,
                page_number=r.page_number,
                chunk_id=r.chunk_id,
                chunk_index=r.chunk_index,
                source=r.source,
                content=r.content,
                upload_timestamp=r.upload_timestamp,
                section_title=r.section_title,
                token_count=r.token_count,
            )
            for r in rows
        ]
        self.bm25_index.load_chunks(chunks)
        logger.info("Synchronized BM25 index with %d persisted chunks.", len(chunks))
        return len(chunks)

    async def upload_files(
        self,
        session: AsyncSession,
        files: list[tuple[str, str | None, bytes]],
    ) -> MultiDocumentUploadResponse:
        """Ingest one or more uploaded PDFs while preventing duplicates and partial corruption."""
        existing_rows = (
            await session.execute(select(DocumentRecord.file_hash, DocumentRecord.id))
        ).all()
        hash_lookup = {row[0]: row[1] for row in existing_rows}

        results: list[DocumentUploadItemResult] = []
        uploaded_count = 0
        duplicate_count = 0
        failed_count = 0

        for filename, content_type, raw_bytes in files:
            try:
                ingestion = self.ingestion_pipeline.process_bytes(
                    raw_bytes=raw_bytes,
                    original_filename=filename,
                    content_type=content_type,
                    existing_hash_lookup=hash_lookup,
                )

                # Index into ChromaDB + BM25 before committing relational rows
                self.vector_store.add_chunks(ingestion.chunks)
                self.bm25_index.add_chunks(ingestion.chunks)

                doc_record = DocumentRecord(
                    id=ingestion.document_id,
                    filename=ingestion.filename,
                    file_hash=ingestion.file_hash,
                    file_size_bytes=ingestion.file_size_bytes,
                    storage_path=str(ingestion.storage_path),
                    page_count=ingestion.extracted.page_count,
                    chunk_count=len(ingestion.chunks),
                    status="ready",
                    is_scanned=ingestion.extracted.is_scanned,
                    ocr_applied=ingestion.extracted.ocr_applied,
                    upload_timestamp=datetime.now(timezone.utc),
                )
                session.add(doc_record)

                for chunk in ingestion.chunks:
                    session.add(
                        DocumentChunkRecord(
                            chunk_id=chunk.chunk_id,
                            document_id=chunk.document_id,
                            document_name=chunk.document_name,
                            page_number=chunk.page_number,
                            chunk_index=chunk.chunk_index,
                            source=chunk.source,
                            content=chunk.content,
                            section_title=chunk.section_title,
                            token_count=chunk.token_count,
                            upload_timestamp=chunk.upload_timestamp,
                        )
                    )

                await session.flush()
                hash_lookup[ingestion.file_hash] = ingestion.document_id
                uploaded_count += 1
                results.append(
                    DocumentUploadItemResult(
                        filename=ingestion.filename,
                        status="ingested",
                        document=_to_document_out(doc_record),
                        message=f"Ingested {ingestion.extracted.page_count} pages ({len(ingestion.chunks)} chunks).",
                    )
                )

            except DuplicateDocumentError as exc:
                duplicate_count += 1
                existing_doc = await session.get(DocumentRecord, exc.existing_document_id)
                results.append(
                    DocumentUploadItemResult(
                        filename=filename,
                        status="duplicate",
                        document=_to_document_out(existing_doc) if existing_doc else None,
                        message=exc.message,
                    )
                )

            except AssistantError as exc:
                failed_count += 1
                results.append(
                    DocumentUploadItemResult(
                        filename=filename,
                        status="failed",
                        message=exc.message,
                    )
                )

            except Exception as exc:
                failed_count += 1
                logger.exception("Unexpected error ingesting '%s': %s", filename, type(exc).__name__)
                results.append(
                    DocumentUploadItemResult(
                        filename=filename,
                        status="failed",
                        message="Unexpected error while processing PDF document.",
                    )
                )

        return MultiDocumentUploadResponse(
            uploaded_count=uploaded_count,
            duplicate_count=duplicate_count,
            failed_count=failed_count,
            results=results,
        )

    async def list_documents(self, session: AsyncSession) -> list[DocumentOut]:
        stmt = select(DocumentRecord).order_by(DocumentRecord.upload_timestamp.desc())
        rows = (await session.execute(stmt)).scalars().all()
        return [_to_document_out(row) for row in rows]

    async def get_document(self, session: AsyncSession, document_id: str) -> DocumentOut:
        row = await session.get(DocumentRecord, document_id)
        if row is None:
            raise DocumentNotFoundError(document_id)
        return _to_document_out(row)

    async def delete_document(self, session: AsyncSession, document_id: str) -> None:
        row = await session.get(DocumentRecord, document_id)
        if row is None:
            raise DocumentNotFoundError(document_id)

        storage_path = Path(row.storage_path)
        self.vector_store.delete_document(document_id)
        self.bm25_index.remove_document(document_id)
        await session.execute(delete(DocumentRecord).where(DocumentRecord.id == document_id))
        await session.flush()

        if storage_path.exists():
            try:
                storage_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove stored file for document_id=%s", document_id)

    async def get_page_preview(
        self,
        session: AsyncSession,
        document_id: str,
        page_number: int,
    ) -> DocumentPageResponse:
        doc_row = await session.get(DocumentRecord, document_id)
        if doc_row is None:
            raise DocumentNotFoundError(document_id)

        if page_number < 1 or page_number > max(1, doc_row.page_count):
            raise AssistantError(
                f"Page {page_number} is out of range for '{doc_row.filename}' (1-{doc_row.page_count}).",
                status_code=404,
                error_code="PAGE_NOT_FOUND",
            )

        chunk_stmt = (
            select(DocumentChunkRecord)
            .where(
                DocumentChunkRecord.document_id == document_id,
                DocumentChunkRecord.page_number == page_number,
            )
            .order_by(DocumentChunkRecord.chunk_index.asc())
        )
        chunk_rows = (await session.execute(chunk_stmt)).scalars().all()
        chunks_on_page = [
            ChunkMetadata(
                document_id=c.document_id,
                document_name=c.document_name,
                page_number=c.page_number,
                chunk_id=c.chunk_id,
                chunk_index=c.chunk_index,
                source=c.source,
                content=c.content,
                upload_timestamp=c.upload_timestamp,
                section_title=c.section_title,
                token_count=c.token_count,
            )
            for c in chunk_rows
        ]

        page_text = ""
        storage_path = Path(doc_row.storage_path)
        if storage_path.exists():
            pdf_bytes = storage_path.read_bytes()
            pdf_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
            try:
                if 1 <= page_number <= pdf_doc.page_count:
                    raw = pdf_doc.load_page(page_number - 1).get_text("text", sort=True) or ""
                    page_text = clean_extracted_text(raw)
            finally:
                pdf_doc.close()

        if not page_text and chunks_on_page:
            page_text = "\n\n".join(c.content for c in chunks_on_page)

        return DocumentPageResponse(
            document_id=doc_row.id,
            document_name=doc_row.filename,
            page_number=page_number,
            total_pages=doc_row.page_count,
            text=page_text,
            is_scanned_page=doc_row.is_scanned and not bool(page_text),
            chunks_on_page=chunks_on_page,
        )
