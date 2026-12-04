from collections.abc import Mapping, Sequence

from app.retrieval.filters import RetrievalFilters
from app.retrieval.schemas import RetrievedChunk
from evaluation.retrieval.metrics import (
    RetrievalEvalCase,
    RetrievalEvalSummary,
    evaluate_retrieval_suite,
)


def compare_retrievers(
    retrievers: Mapping[str, object],
    cases: Sequence[RetrievalEvalCase],
    *,
    filters: RetrievalFilters,
    k: int = 5,
) -> dict[str, RetrievalEvalSummary]:
    """Evaluate multiple retrievers against the same queries and filters.

    Evaluates document-level recall/precision/MRR/NDCG by mapping each
    retrieved chunk to str(chunk.document_id).
    """
    summaries: dict[str, RetrievalEvalSummary] = {}

    for name, retriever in retrievers.items():
        def _run(query: str, limit: int, _r=retriever) -> list[str]:
            chunks: list[RetrievedChunk] = _r.retrieve(
                query,
                filters=filters,
                top_k=limit,
            )
            return [str(chunk.document_id) for chunk in chunks]

        summaries[name] = evaluate_retrieval_suite(
            name,
            _run,
            cases,
            k=k,
        )

    return summaries
