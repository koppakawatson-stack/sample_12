"""Token counting utility powered by tiktoken with offline-safe fallback."""

from functools import lru_cache
import logging
import re

import tiktoken

logger = logging.getLogger(__name__)
_WORD_OR_PUNCT_RE = re.compile(r"\w+|[^\w\s]")


class TokenCounter:
    """Counts and truncates tokens via tiktoken, falling back gracefully if BPE file is uncached."""

    def __init__(self, encoding_name: str = "cl100k_base"):
        self.encoding_name = encoding_name
        self._encoding = _load_encoding_safe(encoding_name)

    @property
    def uses_tiktoken(self) -> bool:
        return self._encoding is not None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._encoding is not None:
            return len(self._encoding.encode(text, disallowed_special=()))
        # Approximate BPE tokens offline (~1.3x word/punctuation count)
        pieces = _WORD_OR_PUNCT_RE.findall(text)
        return max(1, int(len(pieces) * 1.2))

    def tail_text(self, text: str, max_tokens: int) -> str:
        """Return up to the last max_tokens of text without breaking words."""
        if not text or max_tokens <= 0:
            return ""
        if self._encoding is not None:
            tokens = self._encoding.encode(text, disallowed_special=())
            if len(tokens) <= max_tokens:
                return text.strip()
            decoded = self._encoding.decode(tokens[-max_tokens:]).strip()
            first_space = decoded.find(" ")
            if 0 < first_space < 25:
                decoded = decoded[first_space + 1 :].strip()
            return decoded

        words = text.split()
        approx_words = max(1, int(max_tokens / 1.25))
        if len(words) <= approx_words:
            return text.strip()
        return " ".join(words[-approx_words:]).strip()

    def truncate_text(self, text: str, max_tokens: int) -> str:
        """Truncate text to fit within max_tokens."""
        if not text or max_tokens <= 0:
            return ""
        if self._encoding is not None:
            tokens = self._encoding.encode(text, disallowed_special=())
            if len(tokens) <= max_tokens:
                return text
            return self._encoding.decode(tokens[:max_tokens]).strip()

        words = text.split()
        approx_words = max(1, int(max_tokens / 1.25))
        return " ".join(words[:approx_words]).strip()


@lru_cache(maxsize=4)
def _load_encoding_safe(encoding_name: str):
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception as exc:
        logger.warning(
            "Could not load tiktoken encoding '%s' (%s); using offline fallback estimator.",
            encoding_name,
            type(exc).__name__,
        )
        return None
