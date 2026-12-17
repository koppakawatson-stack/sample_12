"""Document ingestion package: PDF validation, extraction, OCR hook, and semantic chunking."""

from app.ingestion.chunker import SemanticDocumentChunker
from app.ingestion.extractor import ExtractedDocument, ExtractedPage, PDFExtractor, clean_extracted_text
from app.ingestion.ocr import BaseOCRProvider, CallableOCRProvider, NoOpOCRProvider
from app.ingestion.pipeline import IngestionPipeline, IngestionResult

__all__ = [
    "BaseOCRProvider",
    "CallableOCRProvider",
    "ExtractedDocument",
    "ExtractedPage",
    "IngestionPipeline",
    "IngestionResult",
    "NoOpOCRProvider",
    "PDFExtractor",
    "SemanticDocumentChunker",
    "clean_extracted_text",
]
