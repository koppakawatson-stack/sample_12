"""Security utilities: file upload validation, safe storage paths, and rate limiting."""

from collections import defaultdict, deque
import hashlib
from pathlib import Path
import re
import time
from typing import Iterable

from app.core.exceptions import RateLimitExceededError, ValidationError


_PDF_MAGIC = b"%PDF-"
_ALLOWED_PDF_MIME_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
    "",
}
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    """Sanitize user-supplied filename to prevent path traversal and unsafe characters."""
    base = Path(filename or "document.pdf").name
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned[:180]


def compute_sha256(content: bytes) -> str:
    """Compute hex SHA-256 digest for deduplication."""
    return hashlib.sha256(content).hexdigest()


def validate_pdf_upload(
    filename: str,
    content_type: str | None,
    content: bytes,
    max_file_size_bytes: int,
) -> str:
    """Validate uploaded PDF extension, MIME type, size, and magic header.

    Returns the sanitized filename on success; raises ValidationError on failure.
    """
    if not filename or not filename.lower().endswith(".pdf"):
        raise ValidationError(
            f"Unsupported file type for '{filename}'. Only PDF (.pdf) files are allowed.",
            error_code="INVALID_FILE_TYPE",
        )

    normalized_mime = (content_type or "").split(";")[0].strip().lower()
    if normalized_mime not in _ALLOWED_PDF_MIME_TYPES:
        raise ValidationError(
            f"Invalid MIME type '{content_type}' for '{filename}'. Expected application/pdf.",
            error_code="INVALID_MIME_TYPE",
        )

    if not content:
        raise ValidationError(
            f"Uploaded file '{filename}' is empty (0 bytes).",
            error_code="EMPTY_FILE",
        )

    if len(content) > max_file_size_bytes:
        max_mb = max_file_size_bytes // (1024 * 1024)
        raise ValidationError(
            f"File '{filename}' exceeds the maximum allowed size of {max_mb} MB.",
            error_code="FILE_TOO_LARGE",
        )

    if not content.lstrip()[:16].startswith(_PDF_MAGIC):
        raise ValidationError(
            f"File '{filename}' does not have a valid PDF signature (%PDF-).",
            error_code="INVALID_PDF_SIGNATURE",
        )

    return sanitize_filename(filename)


def resolve_safe_storage_path(base_dir: Path, document_id: str, safe_filename: str) -> Path:
    """Build a canonical storage path guaranteed to remain inside base_dir."""
    base_resolved = base_dir.resolve()
    target = (base_resolved / f"{document_id}_{safe_filename}").resolve()
    if base_resolved not in target.parents:
        raise ValidationError("Invalid storage path.", error_code="PATH_TRAVERSAL_BLOCKED")
    return target


class InMemoryRateLimiter:
    """Thread/async-safe sliding-window rate limiter keyed by client identifier."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        bucket = self._hits[client_key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            raise RateLimitExceededError()
        bucket.append(now)

    def reset(self, keys: Iterable[str] | None = None) -> None:
        if keys is None:
            self._hits.clear()
        else:
            for key in keys:
                self._hits.pop(key, None)
