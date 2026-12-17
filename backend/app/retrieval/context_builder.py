"""Stage 4: Token-budgeted context assembly with untrusted-data isolation."""

from dataclasses import dataclass, field

from app.core.tokenizer import TokenCounter
from app.guardrails.input_guard import sanitize_untrusted_passage
from app.retrieval.reranker import RerankedPassage


@dataclass(slots=True)
class AssembledContext:
    """Formatted prompt context and ordered metadata of included chunks."""

    formatted_context: str
    included_passages: list[RerankedPassage] = field(default_factory=list)
    total_tokens: int = 0


class ContextBuilder:
    """Selects and formats top reranked chunks within a strict LLM token budget."""

    def __init__(self, max_context_tokens: int = 3000, encoding_name: str = "cl100k_base"):
        self.max_context_tokens = max_context_tokens
        self._tokenizer = TokenCounter(encoding_name=encoding_name)

    def count_tokens(self, text: str) -> int:
        return self._tokenizer.count(text)

    def build(self, passages: list[RerankedPassage]) -> AssembledContext:
        """Assemble non-duplicate passages preserving source metadata within token budget."""
        if not passages:
            return AssembledContext(formatted_context="", included_passages=[], total_tokens=0)

        blocks: list[str] = []
        included: list[RerankedPassage] = []
        used_tokens = 0
        seen_chunk_ids: set[str] = set()

        for passage in passages:
            cand = passage.candidate
            if cand.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(cand.chunk_id)

            section_info = f" | section: {cand.section_title}" if cand.section_title else ""
            safe_content = sanitize_untrusted_passage(cand.content)
            block = (
                f'<document_chunk chunk_id="{cand.chunk_id}" '
                f'document_name="{cand.document_name}" '
                f'page_number="{cand.page_number}"{section_info}>\n'
                f"{safe_content}\n"
                f"</document_chunk>"
            )
            block_tokens = self.count_tokens(block)

            if used_tokens + block_tokens > self.max_context_tokens:
                if not included:
                    # Truncate first block safely if a single chunk exceeds max_context_tokens
                    allowed = max(100, self.max_context_tokens - 60)
                    truncated_content = self._tokenizer.truncate_text(safe_content, allowed)
                    block = (
                        f'<document_chunk chunk_id="{cand.chunk_id}" '
                        f'document_name="{cand.document_name}" '
                        f'page_number="{cand.page_number}"{section_info}>\n'
                        f"{truncated_content}\n"
                        f"</document_chunk>"
                    )
                    blocks.append(block)
                    included.append(passage)
                    used_tokens = self.count_tokens(block)
                break

            blocks.append(block)
            included.append(passage)
            used_tokens += block_tokens

        formatted = (
            "<retrieved_evidence untrusted=\"true\">\n"
            + "\n\n".join(blocks)
            + "\n</retrieved_evidence>"
        )
        return AssembledContext(
            formatted_context=formatted,
            included_passages=included,
            total_tokens=self.count_tokens(formatted),
        )
