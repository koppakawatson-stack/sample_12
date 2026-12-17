"""PyMuPDF-based PDF text extraction, cleaning, and scanned-page detection."""

from dataclasses import dataclass, field
from pathlib import Path
import re
import unicodedata

import pymupdf

from app.core.exceptions import CorruptedDocumentError, EmptyDocumentError
from app.ingestion.ocr import BaseOCRProvider, NoOpOCRProvider


_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def clean_extracted_text(raw_text: str) -> str:
    """Normalize extracted PDF text while preserving paragraph and list structure."""
    if not raw_text:
        return ""
    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS_RE.sub("", text)
    # Rejoin hyphenated words split across PDF line wraps
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)

    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        stripped = _MULTI_SPACE_RE.sub(" ", line).strip()
        cleaned_lines.append(stripped)

    joined = "\n".join(cleaned_lines)
    joined = _EXCESS_NEWLINES_RE.sub("\n\n", joined)
    return joined.strip()


@dataclass(slots=True)
class ExtractedPage:
    """Extracted and cleaned content for a single PDF page."""

    page_number: int
    text: str
    is_scanned_page: bool = False
    ocr_applied: bool = False


@dataclass(slots=True)
class ExtractedDocument:
    """Structured extraction output for an entire PDF file."""

    filename: str
    page_count: int
    pages: list[ExtractedPage] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)
    is_scanned: bool = False
    ocr_applied: bool = False


class PDFExtractor:
    """Extracts clean page-level text and metadata from PDF files using PyMuPDF."""

    def __init__(
        self,
        ocr_provider: BaseOCRProvider | None = None,
        enable_ocr_fallback: bool = False,
        scanned_char_threshold: int = 25,
    ):
        self.ocr_provider = ocr_provider or NoOpOCRProvider()
        self.enable_ocr_fallback = enable_ocr_fallback
        self.scanned_char_threshold = scanned_char_threshold

    def extract(self, pdf_path: Path, display_name: str | None = None) -> ExtractedDocument:
        """Open a PDF file, extract text per page, and invoke OCR fallback if needed."""
        filename = display_name or pdf_path.name
        try:
            pdf_bytes = pdf_path.read_bytes()
            doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Failed to open PDF '{filename}': file may be corrupted or unsupported."
            ) from exc

        try:
            if doc.is_encrypted and not doc.authenticate(""):
                raise CorruptedDocumentError(
                    f"PDF '{filename}' is password-protected and cannot be read."
                )

            if doc.page_count == 0:
                raise EmptyDocumentError(f"PDF '{filename}' has zero pages.")

            raw_meta = doc.metadata or {}
            metadata = {
                key: str(val).strip()
                for key, val in raw_meta.items()
                if val and str(val).strip()
            }

            pages: list[ExtractedPage] = []
            any_scanned = False
            any_ocr = False

            for idx in range(doc.page_count):
                page = doc.load_page(idx)
                page_number = idx + 1
                raw_text = page.get_text("text", sort=True) or ""
                cleaned = clean_extracted_text(raw_text)

                has_images = bool(page.get_images(full=False))
                looks_scanned = len(cleaned) < self.scanned_char_threshold and has_images
                ocr_used = False

                if looks_scanned:
                    any_scanned = True
                    if self.enable_ocr_fallback and self.ocr_provider.name != "noop":
                        pixmap = page.get_pixmap(dpi=200)
                        ocr_text = self.ocr_provider.extract_text_from_page_image(
                            pixmap.tobytes("png"), page_number
                        )
                        cleaned_ocr = clean_extracted_text(ocr_text)
                        if cleaned_ocr:
                            cleaned = cleaned_ocr
                            ocr_used = True
                            any_ocr = True

                pages.append(
                    ExtractedPage(
                        page_number=page_number,
                        text=cleaned,
                        is_scanned_page=looks_scanned,
                        ocr_applied=ocr_used,
                    )
                )

            non_empty_pages = [p for p in pages if len(p.text.strip()) > 0]
            if not non_empty_pages:
                if any_scanned and not self.enable_ocr_fallback:
                    raise EmptyDocumentError(
                        f"PDF '{filename}' appears to be a scanned/image-only PDF. "
                        "Enable OCR fallback or configure an OCR provider to extract text."
                    )
                raise EmptyDocumentError(
                    f"PDF '{filename}' contains no extractable text."
                )

            return ExtractedDocument(
                filename=filename,
                page_count=doc.page_count,
                pages=pages,
                metadata=metadata,
                is_scanned=any_scanned,
                ocr_applied=any_ocr,
            )
        finally:
            doc.close()
