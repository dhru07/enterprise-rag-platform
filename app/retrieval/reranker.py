from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from flashrank import Ranker, RerankRequest

from app.retrieval.schemas import RetrievedChunk


@dataclass(frozen=True)
class RerankedChunk:
    """Retrieved chunk enriched with cross-encoder relevance score and rank."""

    chunk: RetrievedChunk
    rerank_score: float
    final_rank: int
    reranker_model: str


class Reranker(Protocol):
    """Protocol for second-stage passage rerankers."""

    model_name: str

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RerankedChunk]:
        """Re-score and re-order candidate chunks for a query."""
        ...


class NoOpReranker:
    """Pass-through reranker preserving incoming retrieval order as a baseline."""

    model_name = "noop"

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RerankedChunk]:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if not candidates:
            return []

        limited = candidates[:top_k] if top_k is not None else candidates
        return [
            RerankedChunk(
                chunk=chunk,
                rerank_score=float(chunk.score),
                final_rank=rank,
                reranker_model=self.model_name,
            )
            for rank, chunk in enumerate(limited, start=1)
        ]


class CallableReranker:
    """Adapter wrapping a scoring function (query, passages) -> scores."""

    def __init__(
        self,
        *,
        score_fn: Callable[[str, Sequence[str]], Sequence[float]],
        model_name: str = "callable-cross-encoder",
    ) -> None:
        self.score_fn = score_fn
        self.model_name = model_name

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RerankedChunk]:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if not candidates:
            return []

        scores = list(self.score_fn(query, [c.content for c in candidates]))
        if len(scores) != len(candidates):
            raise ValueError(
                f"Expected {len(candidates)} rerank scores, got {len(scores)}."
            )

        indexed = [
            (float(score), idx, chunk)
            for idx, (score, chunk) in enumerate(
                zip(scores, candidates, strict=True)
            )
        ]
        indexed.sort(key=lambda item: (-item[0], item[1]))

        limited = indexed[:top_k] if top_k is not None else indexed
        return [
            RerankedChunk(
                chunk=chunk,
                rerank_score=score,
                final_rank=rank,
                reranker_model=self.model_name,
            )
            for rank, (score, _, chunk) in enumerate(limited, start=1)
        ]


class FlashRankReranker:
    """Local ONNX cross-encoder reranker backed by FlashRank."""

    def __init__(
        self,
        *,
        model_name: str = "ms-marco-MiniLM-L-12-v2",
        cache_dir: str = "/tmp/flashrank",
        max_length: int = 512,
        ranker: Any | None = None,
    ) -> None:
        if max_length <= 0:
            raise ValueError("max_length must be greater than zero.")

        self.model_name = model_name
        self.cache_dir = cache_dir
        self.max_length = max_length
        self._ranker = ranker

    def _get_ranker(self) -> Any:
        if self._ranker is None:
            self._ranker = Ranker(
                model_name=self.model_name,
                cache_dir=self.cache_dir,
                max_length=self.max_length,
            )
        return self._ranker

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RerankedChunk]:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if not candidates:
            return []

        passages = [
            {"id": idx, "text": chunk.content}
            for idx, chunk in enumerate(candidates)
        ]
        request = RerankRequest(query=query, passages=passages)
        ranked_items = self._get_ranker().rerank(request)

        # Normalize sort order deterministically (highest score, then original index).
        scored: list[tuple[float, int, RetrievedChunk]] = []
        for item in ranked_items:
            idx = int(item["id"])
            score = float(item["score"])
            scored.append((score, idx, candidates[idx]))

        scored.sort(key=lambda entry: (-entry[0], entry[1]))
        limited = scored[:top_k] if top_k is not None else scored

        return [
            RerankedChunk(
                chunk=chunk,
                rerank_score=score,
                final_rank=rank,
                reranker_model=self.model_name,
            )
            for rank, (score, _, chunk) in enumerate(limited, start=1)
        ]
