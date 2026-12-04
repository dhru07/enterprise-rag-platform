import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field


def _dedupe_preserving_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Compute Recall@K over deduplicated top-K retrieved identifiers."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k_ids = set(_dedupe_preserving_order(retrieved_ids)[:k])
    return len(top_k_ids & relevant_ids) / len(relevant_ids)


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Compute Precision@K as |top-K hits| / k over deduplicated retrieved IDs."""
    if k <= 0 or not retrieved_ids:
        return 0.0
    top_k_ids = _dedupe_preserving_order(retrieved_ids)[:k]
    hits = sum(1 for item in top_k_ids if item in relevant_ids)
    return hits / k


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
) -> float:
    """Compute Reciprocal Rank (1 / first relevant 1-based rank)."""
    if not relevant_ids:
        return 0.0
    for rank, item in enumerate(_dedupe_preserving_order(retrieved_ids), start=1):
        if item in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Compute binary-relevance NDCG@K over deduplicated top-K retrieved IDs."""
    if k <= 0 or not relevant_ids or not retrieved_ids:
        return 0.0

    top_k_ids = _dedupe_preserving_order(retrieved_ids)[:k]
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(top_k_ids, start=1)
        if item in relevant_ids
    )
    ideal_hits = min(k, len(relevant_ids))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


@dataclass(frozen=True)
class RetrievalEvalCase:
    """Single deterministic retrieval evaluation query with expected/forbidden IDs."""

    case_id: str
    query: str
    relevant_ids: set[str]
    forbidden_ids: set[str] = field(default_factory=set)
    category: str = "general"


@dataclass(frozen=True)
class RetrievalCaseResult:
    """Measured metrics for one retrieval evaluation case."""

    case_id: str
    category: str
    recall_at_k: float
    precision_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    forbidden_leaks: int
    latency_ms: float


@dataclass(frozen=True)
class RetrievalEvalSummary:
    """Aggregate retrieval metrics across an evaluation suite."""

    retriever_name: str
    k: int
    total_cases: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    mrr: float
    mean_ndcg_at_k: float
    total_forbidden_leaks: int
    avg_latency_ms: float
    p95_latency_ms: float
    case_results: list[RetrievalCaseResult]


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[index]


def evaluate_retrieval_suite(
    retriever_name: str,
    retrieve_ids_fn: Callable[[str, int], Sequence[str]],
    cases: Sequence[RetrievalEvalCase],
    *,
    k: int = 5,
) -> RetrievalEvalSummary:
    """Run retrieval cases and compute Recall@K, Precision@K, MRR, NDCG@K, and latency."""
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    if not cases:
        raise ValueError("Evaluation suite requires at least one case.")

    results: list[RetrievalCaseResult] = []
    for case in cases:
        start = time.perf_counter()
        retrieved_ids = list(retrieve_ids_fn(case.query, k))
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        top_k = set(_dedupe_preserving_order(retrieved_ids)[:k])
        leaks = len(top_k & case.forbidden_ids)

        results.append(
            RetrievalCaseResult(
                case_id=case.case_id,
                category=case.category,
                recall_at_k=recall_at_k(retrieved_ids, case.relevant_ids, k),
                precision_at_k=precision_at_k(retrieved_ids, case.relevant_ids, k),
                reciprocal_rank=reciprocal_rank(retrieved_ids, case.relevant_ids),
                ndcg_at_k=ndcg_at_k(retrieved_ids, case.relevant_ids, k),
                forbidden_leaks=leaks,
                latency_ms=elapsed_ms,
            )
        )

    n = len(results)
    latencies = [item.latency_ms for item in results]

    return RetrievalEvalSummary(
        retriever_name=retriever_name,
        k=k,
        total_cases=n,
        mean_recall_at_k=sum(item.recall_at_k for item in results) / n,
        mean_precision_at_k=sum(item.precision_at_k for item in results) / n,
        mrr=sum(item.reciprocal_rank for item in results) / n,
        mean_ndcg_at_k=sum(item.ndcg_at_k for item in results) / n,
        total_forbidden_leaks=sum(item.forbidden_leaks for item in results),
        avg_latency_ms=sum(latencies) / n,
        p95_latency_ms=_percentile(latencies, 0.95),
        case_results=results,
    )
