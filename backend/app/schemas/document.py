"""Pydantic schemas for document ingestion, listing, and source page previews."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    document_id: str
    document_name: str
    page_number: int = Field(ge=1)
    chunk_id: str
    chunk_index: int = Field(ge=0)
    source: str
    content: str
    upload_timestamp: str
    section_title: str | None = None
    token_count: int = Field(default=0, ge=0)


class DocumentOut(BaseModel):
    id: str
    filename: str
    file_hash: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    status: Literal["processing", "ready", "failed"]
    is_scanned: bool = False
    ocr_applied: bool = False
    summary: str | None = None
    upload_timestamp: datetime


class DocumentUploadItemResult(BaseModel):
    filename: str
    status: Literal["ingested", "duplicate", "failed"]
    document: DocumentOut | None = None
    message: str


class MultiDocumentUploadResponse(BaseModel):
    uploaded_count: int
    duplicate_count: int
    failed_count: int
    results: list[DocumentUploadItemResult]


class DocumentListResponse(BaseModel):
    total: int
    documents: list[DocumentOut]


class DocumentPageResponse(BaseModel):
    document_id: str
    document_name: str
    page_number: int
    total_pages: int
    text: str
    is_scanned_page: bool = False
    chunks_on_page: list[ChunkMetadata] = Field(default_factory=list)
