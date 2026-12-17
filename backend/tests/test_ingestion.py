"""Unit tests for PDF validation, extraction, OCR extension, and semantic chunking."""

from io import BytesIO

import pymupdf
import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.core.config import Settings
from app.core.exceptions import (
    CorruptedDocumentError,
    DuplicateDocumentError,
    EmptyDocumentError,
    ValidationError,
)
from app.ingestion.ocr import CallableOCRProvider
from app.ingestion.pipeline import IngestionPipeline


def _build_pdf_bytes(pages_lines: list[list[str]]) -> bytes:
    """Create a valid multi-page PDF in memory using ReportLab."""
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    for page_lines in pages_lines:
        y = 750
        for line in page_lines:
            c.drawString(50, y, line)
            y -= 18
        c.showPage()
    c.save()
    return buffer.getvalue()


def _build_image_only_pdf_bytes() -> bytes:
    """Create a PDF page containing only an image (simulating a scanned PDF)."""
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), False)
    pix.set_rect(pix.irect, (200, 200, 200))
    page.insert_image(pymupdf.Rect(20, 20, 220, 220), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


def _make_settings(tmp_path, **overrides) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        chroma_persist_dir=tmp_path / "data" / "chroma_db",
        **overrides,
    )


def test_valid_multipage_pdf_ingestion_and_metadata(tmp_path):
    settings = _make_settings(tmp_path, chunk_size_tokens=160, chunk_overlap_tokens=30)
    pipeline = IngestionPipeline(settings=settings)
    pdf_bytes = _build_pdf_bytes(
        [
            [
                "1. SYSTEM ARCHITECTURE",
                "The platform uses FastAPI and ChromaDB for multi-document retrieval.",
                "- Dense embeddings via Hugging Face Sentence Transformers",
                "- Sparse keyword retrieval via BM25Okapi",
                "- Reciprocal Rank Fusion and Cross-Encoder reranking",
            ],
            [
                "2. SECURITY CONTROLS",
                "All uploaded PDF documents are treated strictly as untrusted data.",
                "Secret keys are loaded exclusively from environment variables.",
            ],
        ]
    )

    result = pipeline.process_bytes(pdf_bytes, "architecture_spec.pdf")
    assert result.filename == "architecture_spec.pdf"
    assert result.extracted.page_count == 2
    assert len(result.chunks) >= 2

    required_keys = {
        "document_id",
        "document_name",
        "page_number",
        "chunk_id",
        "chunk_index",
        "source",
        "content",
        "upload_timestamp",
    }
    for idx, chunk in enumerate(result.chunks):
        dumped = chunk.model_dump()
        assert required_keys.issubset(dumped.keys())
        assert chunk.document_id == result.document_id
        assert chunk.document_name == "architecture_spec.pdf"
        assert chunk.chunk_index == idx
        assert chunk.page_number in (1, 2)
        assert chunk.token_count > 0


def test_empty_pdf_raises_empty_document_error(tmp_path):
    settings = _make_settings(tmp_path)
    pipeline = IngestionPipeline(settings=settings)
    empty_pdf = _build_pdf_bytes([["   ", ""]])
    with pytest.raises(EmptyDocumentError):
        pipeline.process_bytes(empty_pdf, "empty.pdf")


def test_corrupted_pdf_raises_corrupted_document_error(tmp_path):
    settings = _make_settings(tmp_path)
    pipeline = IngestionPipeline(settings=settings)
    corrupt_bytes = b"%PDF-1.7\n%corrupted-stream-not-valid-xref"
    with pytest.raises(CorruptedDocumentError):
        pipeline.process_bytes(corrupt_bytes, "corrupt.pdf")


def test_invalid_file_type_and_oversize_rejected(tmp_path):
    settings = _make_settings(tmp_path, max_file_size_mb=1)
    pipeline = IngestionPipeline(settings=settings)

    with pytest.raises(ValidationError):
        pipeline.process_bytes(b"plain text", "notes.txt", "text/plain")

    with pytest.raises(ValidationError):
        pipeline.process_bytes(b"not a pdf header", "fake.pdf", "application/pdf")

    oversized = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 50))
    with pytest.raises(ValidationError):
        pipeline.process_bytes(oversized, "huge.pdf", "application/pdf")


def test_duplicate_pdf_detected_by_sha256(tmp_path):
    settings = _make_settings(tmp_path)
    pipeline = IngestionPipeline(settings=settings)
    pdf_bytes = _build_pdf_bytes([["1. OVERVIEW", "This technical document describes RAG."]])

    first = pipeline.process_bytes(pdf_bytes, "doc_v1.pdf")
    existing = {first.file_hash: first.document_id}

    with pytest.raises(DuplicateDocumentError) as exc_info:
        pipeline.process_bytes(pdf_bytes, "doc_copy.pdf", existing_hash_lookup=existing)
    assert exc_info.value.existing_document_id == first.document_id


def test_scanned_pdf_and_ocr_extension_point(tmp_path):
    scanned_bytes = _build_image_only_pdf_bytes()

    settings_no_ocr = _make_settings(tmp_path, enable_ocr_fallback=False)
    pipeline_no_ocr = IngestionPipeline(settings=settings_no_ocr)
    with pytest.raises(EmptyDocumentError, match="scanned"):
        pipeline_no_ocr.process_bytes(scanned_bytes, "scanned.pdf")

    settings_with_ocr = _make_settings(tmp_path, enable_ocr_fallback=True)
    ocr_provider = CallableOCRProvider(
        lambda img, page_no: f"OCR extracted enterprise specification content from page {page_no}.",
        provider_name="mock-tesseract",
    )
    pipeline_with_ocr = IngestionPipeline(settings=settings_with_ocr, ocr_provider=ocr_provider)
    result = pipeline_with_ocr.process_bytes(scanned_bytes, "scanned.pdf")
    assert result.extracted.is_scanned is True
    assert result.extracted.ocr_applied is True
    assert "OCR extracted enterprise specification" in result.chunks[0].content
