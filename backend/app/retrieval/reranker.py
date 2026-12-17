"""Stage 3: Cross-Encoder contextual reranking and passage deduplication."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging
import threading

from app.retrieval.bm25_index import tokenize_for_bm25
from app.retrieval.hybrid_retriever import HybridCandidate

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RerankedPassage:
    """Candidate passage scored by Cross-Encoder reranking."""

    candidate: HybridCandidate
    rerank_score: float


def _jaccard_similarity(text_a: str, text_b: str) -> float:
    tokens_a = set(tokenize_for_bm25(text_a))
    tokens_b = set(tokenize_for_bm25(text_b))
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return intersection / union if union else 0.0


def deduplicate_passages(
    passages: list[RerankedPassage],
    similarity_threshold: float = 0.85,
) -> list[RerankedPassage]:
    """Remove redundant near-duplicate passages while keeping highest-ranked items."""
    selected: list[RerankedPassage] = []
    seen_ids: set[str] = set()
    for item in passages:
        cid = item.candidate.chunk_id
        if cid in seen_ids:
            continue
        is_redundant = any(
            _jaccard_similarity(item.candidate.content, kept.candidate.content) >= similarity_threshold
            for kept in selected
        )
        if not is_redundant:
            selected.append(item)
            seen_ids.add(cid)
    return selected


class BaseReranker(ABC):
    """Abstract interface for passage rerankers."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[HybridCandidate],
        top_k: int = 5,
        min_score: float = -10.0,
    ) -> list[RerankedPassage]:
        """Score, filter, and deduplicate hybrid retrieval candidates."""


class CrossEncoderReranker(BaseReranker):
    """Cross-Encoder passage reranker powered by SentenceTransformers."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        enabled: bool = True,
    ):
        self.model_name = model_name
        self.device = device
        self.enabled = enabled
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    logger.info("Loading Cross-Encoder reranker: %s", self.model_name)
                    self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[HybridCandidate],
        top_k: int = 5,
        min_score: float = -2.5,
    ) -> list[RerankedPassage]:
        if not candidates:
            return []

        if not self.enabled:
            fallback = [
                RerankedPassage(candidate=c, rerank_score=c.rrf_score)
                for c in candidates
            ]
            return deduplicate_passages(fallback)[:top_k]

        model = self._get_model()
        pairs = [(query, c.content) for c in candidates]
        scores = model.predict(pairs, show_progress_bar=False)

        scored = [
            RerankedPassage(candidate=cand, rerank_score=float(score))
            for cand, score in zip(candidates, scores)
            if float(score) >= min_score
        ]
        scored.sort(key=lambda p: p.rerank_score, reverse=True)
        return deduplicate_passages(scored)[:top_k]
