"""OCR extension points for scanned PDFs and image-only pages."""

from abc import ABC, abstractmethod
from collections.abc import Callable


class BaseOCRProvider(ABC):
    """Abstract interface for OCR engines (e.g., Tesseract, PaddleOCR, Cloud Vision)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable OCR provider name."""

    @abstractmethod
    def extract_text_from_page_image(self, image_bytes: bytes, page_number: int) -> str:
        """Extract text from a rendered PNG/JPEG image of a PDF page."""


class NoOpOCRProvider(BaseOCRProvider):
    """Default OCR stub used when OCR fallback is disabled or unavailable."""

    @property
    def name(self) -> str:
        return "noop"

    def extract_text_from_page_image(self, image_bytes: bytes, page_number: int) -> str:
        return ""


class CallableOCRProvider(BaseOCRProvider):
    """Adapter allowing custom OCR callables or third-party engines to plug into ingestion."""

    def __init__(self, ocr_fn: Callable[[bytes, int], str], provider_name: str = "custom"):
        self._ocr_fn = ocr_fn
        self._name = provider_name

    @property
    def name(self) -> str:
        return self._name

    def extract_text_from_page_image(self, image_bytes: bytes, page_number: int) -> str:
        return (self._ocr_fn(image_bytes, page_number) or "").strip()
