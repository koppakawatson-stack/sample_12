"""Independent hallucination detection verifying generated claims against retrieved evidence."""

from dataclasses import dataclass, field
import logging
import re

from app.guardrails.output_guard_helpers import extract_json_dict
from app.llm.base import BaseLLMProvider
from app.prompts.templates import build_verification_prompts
from app.retrieval.bm25_index import tokenize_for_bm25
from app.retrieval.reranker import RerankedPassage

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "has", "have", "had", "been", "being", "will", "would", "could", "should",
    "into", "onto", "about", "such", "also", "than", "then", "their", "there",
    "these", "those", "which", "where", "when", "while", "what", "who", "how",
    "both", "each", "more", "most", "some", "only", "very", "used", "using",
    "based", "according", "document", "documents", "uploaded", "states", "mentions",
}


@dataclass(slots=True)
class HallucinationReport:
    """Result of independent factual grounding verification."""

    is_grounded: bool
    grounding_score: float
    unsupported_claims: list[str] = field(default_factory=list)
    notes: str = ""


class HallucinationChecker:
    """Verifies generated answers against retrieved evidence using lexical + optional LLM checks."""

    def __init__(self, min_grounding_score: float = 0.35):
        self.min_grounding_score = min_grounding_score

    def check_lexical_grounding(
        self,
        answer: str,
        passages: list[RerankedPassage],
    ) -> HallucinationReport:
        """Measure sentence-level and content-token grounding against retrieved passages."""
        if not answer.strip() or not passages:
            return HallucinationReport(
                is_grounded=False,
                grounding_score=0.0,
                unsupported_claims=["No supporting evidence available."],
                notes="Missing answer or retrieved passages.",
            )

        evidence_tokens = set()
        for p in passages:
            evidence_tokens.update(tokenize_for_bm25(p.candidate.content))
            evidence_tokens.update(tokenize_for_bm25(p.candidate.document_name))

        sentences = [
            s.strip()
            for s in _SENTENCE_SPLIT_RE.split(answer)
            if len(s.strip()) >= 12
        ]
        if not sentences:
            sentences = [answer.strip()]

        sentence_scores: list[float] = []
        unsupported: list[str] = []

        for sent in sentences:
            # Strip markdown formatting markers before token comparison
            clean_sent = re.sub(r"[*_`#>\[\]]", " ", sent)
            tokens = [
                t for t in tokenize_for_bm25(clean_sent)
                if len(t) > 2 and t not in _STOPWORDS
            ]
            if not tokens:
                continue
            matched = sum(1 for t in tokens if t in evidence_tokens)
            ratio = matched / len(tokens)
            sentence_scores.append(ratio)
            if ratio < 0.25:
                unsupported.append(sent)

        overall_score = (
            sum(sentence_scores) / len(sentence_scores)
            if sentence_scores
            else 0.0
        )
        is_grounded = overall_score >= self.min_grounding_score and len(unsupported) <= len(sentence_scores) // 2
        notes = (
            f"Lexical grounding score={overall_score:.2f}; "
            f"unsupported_sentences={len(unsupported)}/{len(sentence_scores) or 1}."
        )
        return HallucinationReport(
            is_grounded=is_grounded,
            grounding_score=round(min(1.0, max(0.0, overall_score)), 3),
            unsupported_claims=unsupported,
            notes=notes,
        )

    async def verify(
        self,
        answer: str,
        passages: list[RerankedPassage],
        formatted_context: str,
        llm_provider: BaseLLMProvider | None = None,
        enable_llm_check: bool = True,
    ) -> HallucinationReport:
        """Run lexical grounding verification and optional independent LLM verification pass."""
        lexical_report = self.check_lexical_grounding(answer, passages)
        if not lexical_report.is_grounded:
            return lexical_report

        if enable_llm_check and llm_provider is not None and formatted_context:
            try:
                sys_prompt, usr_prompt = build_verification_prompts(answer, formatted_context)
                result = await llm_provider.generate(sys_prompt, usr_prompt)
                parsed = extract_json_dict(result.text)
                if isinstance(parsed, dict) and "is_grounded" in parsed:
                    llm_grounded = bool(parsed["is_grounded"])
                    llm_claims = [
                        str(c) for c in (parsed.get("unsupported_claims") or []) if str(c).strip()
                    ]
                    llm_notes = str(parsed.get("notes") or "").strip()
                    return HallucinationReport(
                        is_grounded=lexical_report.is_grounded and llm_grounded,
                        grounding_score=lexical_report.grounding_score if llm_grounded else min(lexical_report.grounding_score, 0.25),
                        unsupported_claims=llm_claims or lexical_report.unsupported_claims,
                        notes=f"{lexical_report.notes} LLM verifier: {llm_notes}".strip(),
                    )
            except Exception as exc:
                logger.warning("Optional LLM hallucination check failed (%s); keeping lexical result.", type(exc).__name__)

        return lexical_report
