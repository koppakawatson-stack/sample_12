"""Abstract LLM provider interface with token accounting and streaming support."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass


@dataclass(slots=True)
class LLMResult:
    """Standardized response payload from an LLM provider."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class BaseLLMProvider(ABC):
    """Unified interface over configurable LLM backends (Gemini, OpenAI, etc.)."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier such as 'gemini' or 'openai'."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured model identifier."""

    @abstractmethod
    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResult:
        """Generate a complete text/JSON response."""

    @abstractmethod
    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        """Yield incremental text chunks from the LLM."""
