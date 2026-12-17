"""In-memory synchronized BM25 sparse index for keyword-accurate retrieval."""

from dataclasses import dataclass
import re
import threading

from rank_bm25 import BM25Okapi

from app.schemas.document import ChunkMetadata


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text preserving technical identifiers, numbers, and acronyms."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text or "")]


@dataclass(slots=True)
class BM25SearchResult:
    """Single passage returned from sparse BM25 scoring."""

    chunk: ChunkMetadata
    score: float


class BM25Index:
    """Thread-safe BM25 corpus index synchronized with stored document chunks."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._chunks: list[ChunkMetadata] = []
        self._chunk_ids: set[str] = set()
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def _rebuild(self) -> None:
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

    def load_chunks(self, chunks: list[ChunkMetadata]) -> None:
        """Replace index contents cleanly from persisted chunks on startup."""
        with self._lock:
            self._chunks = list(chunks)
            self._chunk_ids = {c.chunk_id for c in chunks}
            self._tokenized_corpus = [tokenize_for_bm25(c.content) for c in chunks]
            self._rebuild()

    def add_chunks(self, chunks: list[ChunkMetadata]) -> int:
        """Incrementally add chunks while preventing duplicates."""
        with self._lock:
            added = 0
            for chunk in chunks:
                if chunk.chunk_id in self._chunk_ids:
                    continue
                self._chunks.append(chunk)
                self._chunk_ids.add(chunk.chunk_id)
                self._tokenized_corpus.append(tokenize_for_bm25(chunk.content))
                added += 1
            if added > 0:
                self._rebuild()
            return added

    def remove_document(self, document_id: str) -> int:
        """Remove all chunks belonging to a document and refresh the index."""
        with self._lock:
            remaining = [c for c in self._chunks if c.document_id != document_id]
            removed = len(self._chunks) - len(remaining)
            if removed > 0:
                self._chunks = remaining
                self._chunk_ids = {c.chunk_id for c in remaining}
                self._tokenized_corpus = [tokenize_for_bm25(c.content) for c in remaining]
                self._rebuild()
            return removed

    def search(
        self,
        query: str,
        top_k: int = 12,
        document_ids: list[str] | None = None,
    ) -> list[BM25SearchResult]:
        """Return top-k matching chunks ordered by BM25 score."""
        with self._lock:
            if not self._bm25 or not self._chunks:
                return []
            tokens = tokenize_for_bm25(query)
            if not tokens:
                return []

            scores = self._bm25.get_scores(tokens)
            allowed_docs = set(document_ids) if document_ids else None

            ranked: list[BM25SearchResult] = []
            for chunk, score in zip(self._chunks, scores):
                if allowed_docs and chunk.document_id not in allowed_docs:
                    continue
                if float(score) > 0.0:
                    ranked.append(BM25SearchResult(chunk=chunk, score=float(score)))

            ranked.sort(key=lambda item: item.score, reverse=True)
            return ranked[:top_k]

    def count(self) -> int:
        with self._lock:
            return len(self._chunks)
