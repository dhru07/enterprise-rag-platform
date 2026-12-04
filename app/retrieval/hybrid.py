import uuid
from collections.abc import Sequence
from dataclasses import replace

from app.retrieval.dense import DenseRetriever
from app.retrieval.filters import RetrievalFilters
from app.retrieval.schemas import RetrievedChunk
from app.retrieval.sparse import SparseBM25Retriever


def reciprocal_rank_fusion(
    dense_results: Sequence[RetrievedChunk],
    sparse_results: Sequence[RetrievedChunk],
    *,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    top_k: int = 10,
) -> list[RetrievedChunk]:
    """Fuse dense and sparse rankings using Reciprocal Rank Fusion (RRF)."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than zero.")
    if dense_weight < 0.0 or sparse_weight < 0.0:
        raise ValueError("Fusion weights cannot be negative.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    fused: dict[uuid.UUID, RetrievedChunk] = {}
    rrf_scores: dict[uuid.UUID, float] = {}

    for rank, item in enumerate(dense_results, start=1):
        rrf_scores[item.chunk_id] = (
            rrf_scores.get(item.chunk_id, 0.0)
            + dense_weight / (rrf_k + rank)
        )
        fused[item.chunk_id] = replace(
            item,
            retrieval_source="hybrid",
            dense_rank=item.dense_rank or rank,
            dense_score=item.dense_score if item.dense_score is not None else item.score,
        )

    for rank, item in enumerate(sparse_results, start=1):
        rrf_scores[item.chunk_id] = (
            rrf_scores.get(item.chunk_id, 0.0)
            + sparse_weight / (rrf_k + rank)
        )
        existing = fused.get(item.chunk_id)
        sparse_rank = item.sparse_rank or rank
        sparse_score = (
            item.sparse_score if item.sparse_score is not None else item.score
        )
        if existing is None:
            fused[item.chunk_id] = replace(
                item,
                retrieval_source="hybrid",
                sparse_rank=sparse_rank,
                sparse_score=sparse_score,
            )
        else:
            fused[item.chunk_id] = replace(
                existing,
                sparse_rank=sparse_rank,
                sparse_score=sparse_score,
            )

    ranked_items = [
        replace(item, score=rrf_scores[chunk_id])
        for chunk_id, item in fused.items()
    ]
    ranked_items.sort(
        key=lambda item: (
            -item.score,
            -(item.dense_score if item.dense_score is not None else 0.0),
            -(item.sparse_score if item.sparse_score is not None else 0.0),
            str(item.chunk_id),
        )
    )

    return ranked_items[:top_k]


class HybridRetriever:
    """Combines dense semantic and sparse BM25 retrieval via RRF."""

    def __init__(
        self,
        *,
        dense_retriever: DenseRetriever,
        sparse_retriever: SparseBM25Retriever,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> None:
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    def retrieve(
        self,
        query: str,
        *,
        filters: RetrievalFilters,
        top_k: int = 10,
        candidate_k: int | None = None,
    ) -> list[RetrievedChunk]:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        resolved_candidates = candidate_k or max(top_k * 2, 20)

        dense_results = self.dense_retriever.retrieve(
            query,
            filters=filters,
            top_k=resolved_candidates,
        )
        sparse_results = self.sparse_retriever.retrieve(
            query,
            filters=filters,
            top_k=resolved_candidates,
        )

        return reciprocal_rank_fusion(
            dense_results,
            sparse_results,
            rrf_k=self.rrf_k,
            dense_weight=self.dense_weight,
            sparse_weight=self.sparse_weight,
            top_k=top_k,
        )
