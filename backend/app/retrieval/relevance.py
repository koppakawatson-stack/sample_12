"""Stage 5: Configurable relevance validation gate preventing unsupported generation."""

from dataclasses import dataclass

from app.retrieval.bm25_index import tokenize_for_bm25
from app.retrieval.reranker import RerankedPassage


@dataclass(slots=True)
class RelevanceAssessment:
    """Outcome of pre-generation retrieval relevance gating."""

    is_relevant: bool
    reason: str
    top_rrf_score: float = 0.0
    top_rerank_score: float = 0.0
    lexical_overlap_ratio: float = 0.0


class RelevanceValidator:
    """Rejects low-confidence retrieval results before LLM answer generation."""

    def __init__(
        self,
        min_rrf_score: float = 0.008,
        min_rerank_score: float = -2.5,
        reranker_enabled: bool = True,
        min_dense_similarity_if_no_overlap: float = 0.35,
    ):
        self.min_rrf_score = min_rrf_score
        self.min_rerank_score = min_rerank_score
        self.reranker_enabled = reranker_enabled
        self.min_dense_similarity_if_no_overlap = min_dense_similarity_if_no_overlap

    def assess(self, query: str, passages: list[RerankedPassage]) -> RelevanceAssessment:
        if not passages:
            return RelevanceAssessment(
                is_relevant=False,
                reason="No passages survived retrieval and reranking thresholds.",
            )

        top = passages[0]
        top_rrf = top.candidate.rrf_score
        top_rerank = top.rerank_score
        top_dense = top.candidate.dense_score

        if top_rrf < self.min_rrf_score:
            return RelevanceAssessment(
                is_relevant=False,
                reason=f"Top RRF score ({top_rrf:.4f}) is below threshold ({self.min_rrf_score:.4f}).",
                top_rrf_score=top_rrf,
                top_rerank_score=top_rerank,
            )

        if self.reranker_enabled and top_rerank < self.min_rerank_score:
            return RelevanceAssessment(
                is_relevant=False,
                reason=f"Top rerank score ({top_rerank:.3f}) is below threshold ({self.min_rerank_score:.3f}).",
                top_rrf_score=top_rrf,
                top_rerank_score=top_rerank,
            )

        # Compute query-term lexical overlap across top passages as an additional signal
        query_terms = {t for t in tokenize_for_bm25(query) if len(t) > 2}
        if query_terms:
            combined_text = " ".join(p.candidate.content for p in passages[:3])
            passage_terms = set(tokenize_for_bm25(combined_text))
            overlap_ratio = len(query_terms & passage_terms) / len(query_terms)
        else:
            overlap_ratio = 1.0

        # Reject when there is zero meaningful lexical overlap and negative rerank or weak dense similarity
        if overlap_ratio == 0.0:
            if self.reranker_enabled and top_rerank < 0.0:
                return RelevanceAssessment(
                    is_relevant=False,
                    reason="Retrieved passages lack query-term overlap and have negative rerank score.",
                    top_rrf_score=top_rrf,
                    top_rerank_score=top_rerank,
                    lexical_overlap_ratio=overlap_ratio,
                )
            if not self.reranker_enabled and top_dense < self.min_dense_similarity_if_no_overlap:
                return RelevanceAssessment(
                    is_relevant=False,
                    reason="Retrieved passages lack both lexical overlap and sufficient semantic similarity.",
                    top_rrf_score=top_rrf,
                    top_rerank_score=top_rerank,
                    lexical_overlap_ratio=overlap_ratio,
                )

        return RelevanceAssessment(
            is_relevant=True,
            reason="Retrieved evidence meets relevance thresholds.",
            top_rrf_score=top_rrf,
            top_rerank_score=top_rerank,
            lexical_overlap_ratio=overlap_ratio,
        )
