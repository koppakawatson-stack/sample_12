"""Google Gemini LangChain LLM provider with retry and safe error handling."""

import asyncio
from collections.abc import AsyncIterator
import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import Settings
from app.core.exceptions import LLMProviderError
from app.llm.base import BaseLLMProvider, LLMResult

logger = logging.getLogger(__name__)


class GeminiLLMProvider(BaseLLMProvider):
    """LangChain adapter for Google Gemini models."""

    def __init__(self, settings: Settings):
        api_key = settings.gemini_api_key.get_secret_value().strip()
        if not api_key:
            raise LLMProviderError(
                "GEMINI_API_KEY is not configured. Set it in your .env file."
            )
        self._model_name = settings.gemini_model
        self._max_retries = settings.llm_max_retries
        self._client = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=api_key,
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
        )

    @property
    def provider_name(self) -> str:
        return "gemini"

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
                content = response.content
                if isinstance(content, list):
                    text = "".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in content
                    )
                else:
                    text = str(content)

                usage = getattr(response, "usage_metadata", None) or {}
                prompt_tokens = int(usage.get("input_tokens", 0) or 0)
                completion_tokens = int(usage.get("output_tokens", 0) or 0)
                total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)

                return LLMResult(
                    text=text,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                )
            except Exception as exc:
                last_exc = exc
                logger.warning("Gemini invocation attempt %d failed: %s", attempt + 1, type(exc).__name__)
                if attempt < self._max_retries:
                    await asyncio.sleep(1.0 * (2**attempt))

        raise LLMProviderError(f"Gemini API request failed after retries: {type(last_exc).__name__}")

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        try:
            async for chunk in self._client.astream(messages):
                content = chunk.content
                if isinstance(content, list):
                    text = "".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in content
                    )
                else:
                    text = str(content or "")
                if text:
                    yield text
        except Exception as exc:
            logger.warning("Gemini streaming failed: %s", type(exc).__name__)
            raise LLMProviderError(f"Gemini streaming error: {type(exc).__name__}") from exc
