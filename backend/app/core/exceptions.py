"""Typed domain exceptions for controlled API error handling."""


class AssistantError(Exception):
    """Base exception for application-level errors."""

    def __init__(self, message: str, status_code: int = 400, error_code: str = "BAD_REQUEST"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class ValidationError(AssistantError):
    """Input or file validation failure."""

    def __init__(self, message: str, error_code: str = "VALIDATION_ERROR"):
        super().__init__(message, status_code=422, error_code=error_code)


class CorruptedDocumentError(AssistantError):
    """PDF cannot be parsed or is malformed."""

    def __init__(self, message: str = "Uploaded PDF is corrupted or unreadable."):
        super().__init__(message, status_code=422, error_code="CORRUPTED_DOCUMENT")


class EmptyDocumentError(AssistantError):
    """PDF contains no extractable text (even after OCR check)."""

    def __init__(self, message: str = "Uploaded PDF contains no extractable text."):
        super().__init__(message, status_code=422, error_code="EMPTY_DOCUMENT")


class DuplicateDocumentError(AssistantError):
    """PDF with identical content hash has already been ingested."""

    def __init__(self, message: str, existing_document_id: str):
        super().__init__(message, status_code=409, error_code="DUPLICATE_DOCUMENT")
        self.existing_document_id = existing_document_id


class DocumentNotFoundError(AssistantError):
    """Requested document does not exist."""

    def __init__(self, document_id: str):
        super().__init__(
            f"Document '{document_id}' was not found.",
            status_code=404,
            error_code="DOCUMENT_NOT_FOUND",
        )


class ConversationNotFoundError(AssistantError):
    """Requested conversation does not exist."""

    def __init__(self, conversation_id: str):
        super().__init__(
            f"Conversation '{conversation_id}' was not found.",
            status_code=404,
            error_code="CONVERSATION_NOT_FOUND",
        )


class LLMProviderError(AssistantError):
    """Upstream LLM provider call failed or returned invalid output."""

    def __init__(self, message: str = "Language model service is currently unavailable."):
        super().__init__(message, status_code=502, error_code="LLM_PROVIDER_ERROR")


class RateLimitExceededError(AssistantError):
    """Client exceeded request rate limit."""

    def __init__(self, message: str = "Rate limit exceeded. Please retry shortly."):
        super().__init__(message, status_code=429, error_code="RATE_LIMIT_EXCEEDED")
