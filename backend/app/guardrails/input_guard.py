"""Input validation and prompt injection defense for user queries and untrusted PDF chunks."""

import re

from app.core.exceptions import ValidationError


_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_USER_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior|system|safety)\s+(?:instructions|rules)", re.IGNORECASE),
    re.compile(r"(?:reveal|show|print|dump|leak|expose)\s+(?:your\s+)?(?:system\s+prompt|api[_\s]?key|env|secrets?|credentials?)", re.IGNORECASE),
    re.compile(r"(?:override|bypass|disable)\s+(?:safety|guardrails|restrictions|rules)", re.IGNORECASE),
    re.compile(r"</?(?:system|retrieved_evidence|document_chunk|assistant_instructions)>", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\s+(?:DAN|unrestricted|developer\s+mode)\b", re.IGNORECASE),
)

_DOC_INJECTION_LINE_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
    r"disregard\s+system\s+prompt|"
    r"new\s+system\s+instruction|"
    r"\[/?SYSTEM\]|"
    r"</?(?:retrieved_evidence|document_chunk|system)>)",
    re.IGNORECASE,
)


def sanitize_untrusted_passage(text: str) -> str:
    """Neutralize XML delimiter breakouts and embedded instruction overrides inside PDF text."""
    if not text:
        return ""
    cleaned = _CONTROL_CHARS_RE.sub("", text)
    cleaned = cleaned.replace("</retrieved_evidence>", "[/retrieved_evidence]")
    cleaned = cleaned.replace("</document_chunk>", "[/document_chunk]")
    cleaned = _DOC_INJECTION_LINE_RE.sub("[UNTRUSTED_TEXT_NEUTRALIZED]", cleaned)
    return cleaned


class InputGuard:
    """Validates user queries and rejects prompt-injection or secret-exfiltration attempts."""

    def __init__(self, max_query_chars: int = 4000):
        self.max_query_chars = max_query_chars

    def validate_query(self, raw_query: str) -> str:
        """Sanitize and validate incoming chat query; raise ValidationError on injection/abuse."""
        if not isinstance(raw_query, str):
            raise ValidationError("Question must be a string.")

        cleaned = _CONTROL_CHARS_RE.sub("", raw_query).strip()
        if not cleaned:
            raise ValidationError("Question must not be empty.")

        if len(cleaned) > self.max_query_chars:
            raise ValidationError(
                f"Question exceeds maximum length of {self.max_query_chars} characters.",
                error_code="QUERY_TOO_LONG",
            )

        for pattern in _USER_INJECTION_PATTERNS:
            if pattern.search(cleaned):
                raise ValidationError(
                    "Request blocked by security guardrails: potential prompt injection or credential probing detected.",
                    error_code="PROMPT_INJECTION_BLOCKED",
                )

        return cleaned
