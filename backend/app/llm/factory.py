"""Configurable factory returning the active LLM provider (Gemini or OpenAI)."""

from app.core.config import Settings
from app.core.exceptions import LLMProviderError
from app.llm.base import BaseLLMProvider
from app.llm.gemini_provider import GeminiLLMProvider
from app.llm.openai_provider import OpenAILLMProvider


def create_llm_provider(settings: Settings) -> BaseLLMProvider | None:
    """Create the configured LLM provider if its API key is present, else return None."""
    if not settings.is_llm_configured():
        return None
    if settings.llm_provider == "gemini":
        return GeminiLLMProvider(settings)
    if settings.llm_provider == "openai":
        return OpenAILLMProvider(settings)
    raise LLMProviderError(f"Unsupported LLM provider: {settings.llm_provider}")
