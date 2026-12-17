"""Stage 1: Query normalization, conversational reference detection, and follow-up rewriting."""

from collections.abc import Callable
from dataclasses import dataclass
import re
import unicodedata


_FOLLOWUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(it|its|they|them|their|this|that|these|those|such)\b", re.IGNORECASE),
    re.compile(
        r"\b(explain (?:that|more|further)|tell me more|elaborate|clarify|what about|"
        r"how about|the second|the first|the previous|the above|same document|other document)\b",
        re.IGNORECASE,
    ),
)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class ProcessedQuery:
    """Normalized query along with standalone search form for retrieval."""

    original_query: str
    normalized_query: str
    standalone_query: str
    has_conversational_reference: bool
    was_rewritten: bool


class QueryProcessor:
    """Normalizes queries and resolves conversational follow-ups into standalone search queries."""

    def __init__(self, llm_rewriter: Callable[[str, list[dict[str, str]]], str] | None = None):
        self._llm_rewriter = llm_rewriter

    @staticmethod
    def normalize(query: str) -> str:
        """Normalize unicode and collapse redundant whitespace."""
        text = unicodedata.normalize("NFKC", query or "")
        return _WHITESPACE_RE.sub(" ", text).strip()

    @staticmethod
    def detects_conversational_reference(query: str) -> bool:
        """Return True if the query relies on prior conversation context."""
        return any(pattern.search(query) for pattern in _FOLLOWUP_PATTERNS)

    def process(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
        document_names: list[str] | None = None,
    ) -> ProcessedQuery:
        normalized = self.normalize(query)
        has_ref = self.detects_conversational_reference(normalized)
        history = history or []

        if not history or not has_ref:
            return ProcessedQuery(
                original_query=query,
                normalized_query=normalized,
                standalone_query=normalized,
                has_conversational_reference=has_ref,
                was_rewritten=False,
            )

        # Try LLM-based contextual query rewriting if provided
        if self._llm_rewriter is not None:
            try:
                rewritten = self.normalize(self._llm_rewriter(normalized, history))
                if rewritten and len(rewritten) >= 3:
                    return ProcessedQuery(
                        original_query=query,
                        normalized_query=normalized,
                        standalone_query=rewritten,
                        has_conversational_reference=True,
                        was_rewritten=rewritten.lower() != normalized.lower(),
                    )
            except Exception:
                # Fall back deterministically if LLM rewriter fails
                pass

        standalone = self._deterministic_rewrite(normalized, history, document_names or [])
        return ProcessedQuery(
            original_query=query,
            normalized_query=normalized,
            standalone_query=standalone,
            has_conversational_reference=True,
            was_rewritten=standalone.lower() != normalized.lower(),
        )

    @staticmethod
    def _deterministic_rewrite(
        normalized_query: str,
        history: list[dict[str, str]],
        document_names: list[str],
    ) -> str:
        """Deterministic fallback resolving follow-up references using recent user turns."""
        recent_user_turns = [
            turn["content"].strip()
            for turn in history
            if turn.get("role") == "user" and turn.get("content", "").strip()
        ]
        if not recent_user_turns:
            return normalized_query

        last_topic = recent_user_turns[-1]
        lowered = normalized_query.lower()

        # Handle explicit ordinal document references like "second document"
        if "second document" in lowered and len(document_names) >= 2:
            return f"{normalized_query} (Document: {document_names[1]}; Topic: {last_topic})"
        if "first document" in lowered and len(document_names) >= 1:
            return f"{normalized_query} (Document: {document_names[0]}; Topic: {last_topic})"

        return f"{last_topic} — {normalized_query}"
