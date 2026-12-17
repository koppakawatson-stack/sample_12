"""OpenAI LangChain LLM provider with retry and safe error handling."""

import asyncio
from collections.abc import AsyncIterator
import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.core.config import Settings
from app.core.exceptions import LLMProviderError
from app.llm.base import BaseLLMProvider, LLMResult

logger = logging.getLogger(__name__)


class OpenAILLMProvider(BaseLLMProvider):
    """LangChain adapter for OpenAI chat models."""

    def __init__(self, settings: Settings):
        api_key = settings.openai_api_key.get_secret_value().strip()
        if not api_key:
            raise LLMProviderError(
                "OPENAI_API_KEY is not configured. Set it in your .env file."
            )
        self._model_name = settings.openai_model
        self._max_retries = settings.llm_max_retries
        self._client = ChatOpenAI(
            model=settings.openai_model,
            api_key=api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def model_name(self) -> str:
        return self._model_name

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResult:
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.ainvoke(messages)
                usage = getattr(response, "usage_metadata", None) or {}
                prompt_tokens = int(usage.get("input_tokens", 0) or 0)
                completion_tokens = int(usage.get("output_tokens", 0) or 0)
                total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)
                return LLMResult(
                    text=str(response.content or ""),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                )
            except Exception as exc:
                last_exc = exc
                logger.warning("OpenAI invocation attempt %d failed: %s", attempt + 1, type(exc).__name__)
                if attempt < self._max_retries:
                    await asyncio.sleep(1.0 * (2**attempt))

        raise LLMProviderError(f"OpenAI API request failed after retries: {type(last_exc).__name__}")

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        try:
            async for chunk in self._client.astream(messages):
                text = str(chunk.content or "")
                if text:
                    yield text
        except Exception as exc:
            logger.warning("OpenAI streaming failed: %s", type(exc).__name__)
            raise LLMProviderError(f"OpenAI streaming error: {type(exc).__name__}") from exc
