"""End-to-end document ingestion pipeline coordinating validation, extraction, and chunking."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import uuid

from app.core.config import Settings
from app.core.exceptions import DuplicateDocumentError
from app.core.security import compute_sha256, resolve_safe_storage_path, validate_pdf_upload
from app.ingestion.chunker import SemanticDocumentChunker
from app.ingestion.extractor import ExtractedDocument, PDFExtractor
from app.ingestion.ocr import BaseOCRProvider
from app.schemas.document import ChunkMetadata


@dataclass(slots=True)
class IngestionResult:
    """Output produced by ingesting a validated PDF document."""

    document_id: str
    filename: str
    file_hash: str
    file_size_bytes: int
    storage_path: Path
    upload_timestamp: str
    extracted: ExtractedDocument
    chunks: list[ChunkMetadata]


class IngestionPipeline:
    """Validates, stores, extracts, and semantically chunks uploaded PDF files."""

    def __init__(
        self,
        settings: Settings,
        ocr_provider: BaseOCRProvider | None = None,
    ):
        self.settings = settings
        self.extractor = PDFExtractor(
            ocr_provider=ocr_provider,
            enable_ocr_fallback=settings.enable_ocr_fallback,
        )
        self.chunker = SemanticDocumentChunker(
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
            min_chunk_chars=settings.min_chunk_chars,
        )

    def process_bytes(
        self,
        raw_bytes: bytes,
        original_filename: str,
        content_type: str | None = "application/pdf",
        existing_hash_lookup: dict[str, str] | None = None,
    ) -> IngestionResult:
        """Validate, deduplicate, save, extract, and chunk a PDF payload."""
        safe_name = validate_pdf_upload(
            filename=original_filename,
            content_type=content_type,
            content=raw_bytes,
            max_file_size_bytes=self.settings.max_file_size_bytes,
        )

        file_hash = compute_sha256(raw_bytes)
        if existing_hash_lookup and file_hash in existing_hash_lookup:
            raise DuplicateDocumentError(
                message=f"Document '{safe_name}' is a duplicate of an already ingested file.",
                existing_document_id=existing_hash_lookup[file_hash],
            )

        self.settings.ensure_directories()
        document_id = uuid.uuid4().hex
        storage_path = resolve_safe_storage_path(
            self.settings.upload_dir, document_id, safe_name
        )
        storage_path.write_bytes(raw_bytes)

        try:
            extracted = self.extractor.extract(storage_path, display_name=safe_name)
            upload_timestamp = datetime.now(timezone.utc).isoformat()
            chunks = self.chunker.chunk_document(
                extracted=extracted,
                document_id=document_id,
                source=safe_name,
                upload_timestamp=upload_timestamp,
            )
        except Exception:
            # Clean up persisted file if extraction or chunking fails
            if storage_path.exists():
                try:
                    storage_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

        return IngestionResult(
            document_id=document_id,
            filename=safe_name,
            file_hash=file_hash,
            file_size_bytes=len(raw_bytes),
            storage_path=storage_path,
            upload_timestamp=upload_timestamp,
            extracted=extracted,
            chunks=chunks,
        )
