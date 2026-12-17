"""Verifies that LLM citations reference real retrieved chunks, pages, and quoted passages."""

from dataclasses import dataclass, field

from app.retrieval.bm25_index import tokenize_for_bm25
from app.retrieval.reranker import RerankedPassage
from app.schemas.chat import Citation


@dataclass(slots=True)
class CitationValidationResult:
    """Validated and rejected citations after cross-checking retrieved passages."""

    verified_citations: list[Citation] = field(default_factory=list)
    rejected_count: int = 0
    rejection_reasons: list[str] = field(default_factory=list)


class CitationValidator:
    """Prevents fabricated document names, page numbers, chunk IDs, and quotes."""

    def __init__(self, min_quote_overlap: float = 0.45):
        self.min_quote_overlap = min_quote_overlap

    def validate(
        self,
        citations: list[Citation],
        passages: list[RerankedPassage],
    ) -> CitationValidationResult:
        if not citations:
            return CitationValidationResult()

        by_chunk_id = {p.candidate.chunk_id: p.candidate for p in passages}
        verified: list[Citation] = []
        rejected = 0
        reasons: list[str] = []
        seen_keys: set[tuple[str, int, str]] = set()

        for citation in citations:
            candidate = by_chunk_id.get(citation.chunk_id)
            if candidate is None:
                rejected += 1
                reasons.append(f"Unknown chunk_id '{citation.chunk_id}'.")
                continue

            if candidate.document_name.lower() != citation.document_name.strip().lower():
                rejected += 1
                reasons.append(
                    f"Document mismatch for chunk '{citation.chunk_id}': "
                    f"got '{citation.document_name}', expected '{candidate.document_name}'."
                )
                continue

            if candidate.page_number != citation.page_number:
                rejected += 1
                reasons.append(
                    f"Page mismatch for chunk '{citation.chunk_id}': "
                    f"got page {citation.page_number}, expected page {candidate.page_number}."
                )
                continue

            if not self._quote_matches_chunk(citation.quoted_evidence, candidate.content):
                rejected += 1
                reasons.append(
                    f"Quoted evidence for chunk '{citation.chunk_id}' is not supported by chunk content."
                )
                continue

            dedup_key = (candidate.document_id, candidate.page_number, candidate.chunk_id)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            verified.append(
                Citation(
                    document_id=candidate.document_id,
                    document_name=candidate.document_name,
                    page_number=candidate.page_number,
                    chunk_id=candidate.chunk_id,
                    quoted_evidence=citation.quoted_evidence.strip(),
                )
            )

        return CitationValidationResult(
            verified_citations=verified,
            rejected_count=rejected,
            rejection_reasons=reasons,
        )

    def _quote_matches_chunk(self, quote: str, chunk_content: str) -> bool:
        norm_quote = " ".join(quote.lower().split())
        norm_chunk = " ".join(chunk_content.lower().split())
        if not norm_quote or not norm_chunk:
            return False
        if norm_quote in norm_chunk:
            return True

        quote_tokens = tokenize_for_bm25(norm_quote)
        chunk_tokens = set(tokenize_for_bm25(norm_chunk))
        if not quote_tokens:
            return False
        overlap = sum(1 for t in quote_tokens if t in chunk_tokens) / len(quote_tokens)
        return overlap >= self.min_quote_overlap
