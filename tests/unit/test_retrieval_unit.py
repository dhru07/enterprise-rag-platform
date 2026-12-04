import math
import uuid
from datetime import UTC, datetime

from app.retrieval.filters import (
    RetrievalFilters,
    build_qdrant_filter,
    is_version_effective_at,
    resolve_effective_document_ids,
)
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.schemas import RetrievedChunk
from evaluation.retrieval.metrics import (
    RetrievalEvalCase,
    evaluate_retrieval_suite,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def _make_chunk(
    chunk_id: uuid.UUID,
    *,
    score: float,
    source: str = "dense",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        organization_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_version_id=uuid.uuid4(),
        version_number=1,
        chunk_index=0,
        content="Sample chunk",
        content_hash="abc",
        document_title="Doc",
        original_filename="doc.txt",
        file_type="txt",
        page_start=1,
        page_end=1,
        section_title=None,
        publication_status="published",
        score=score,
        retrieval_source=source,  # type: ignore[arg-type]
    )


def test_acl_intersection_never_widens_access():
    org_id = uuid.uuid4()
    doc_a = uuid.uuid4()
    doc_b = uuid.uuid4()
    doc_c = uuid.uuid4()

    empty_acl = RetrievalFilters(organization_id=org_id, allowed_document_ids=[])
    assert resolve_effective_document_ids(empty_acl) == (True, [])
    assert build_qdrant_filter(empty_acl) is None

    disjoint = RetrievalFilters(
        organization_id=org_id,
        allowed_document_ids=[doc_a],
        document_ids=[doc_b],
    )
    assert resolve_effective_document_ids(disjoint) == (True, [])
    assert build_qdrant_filter(disjoint) is None

    narrowed = RetrievalFilters(
        organization_id=org_id,
        allowed_document_ids=[doc_a, doc_b],
        document_ids=[doc_b, doc_c],
    )
    is_empty, effective = resolve_effective_document_ids(narrowed)
    assert is_empty is False
    assert effective == [doc_b]
    assert build_qdrant_filter(narrowed) is not None


def test_empty_metadata_filter_short_circuits():
    filters = RetrievalFilters(organization_id=uuid.uuid4(), file_types=[])
    assert build_qdrant_filter(filters) is None


def test_effective_date_half_open_interval():
    start = datetime(2026, 2, 1, tzinfo=UTC)
    end = datetime(2026, 3, 1, tzinfo=UTC)

    assert is_version_effective_at(start, end, datetime(2026, 1, 31, tzinfo=UTC)) is False
    assert is_version_effective_at(start, end, start) is True
    assert is_version_effective_at(start, end, datetime(2026, 2, 15, tzinfo=UTC)) is True
    assert is_version_effective_at(start, end, end) is False


def test_reciprocal_rank_fusion_combines_and_boosts_shared_hits():
    c1 = uuid.uuid4()
    c2 = uuid.uuid4()
    c3 = uuid.uuid4()

    dense = [
        _make_chunk(c1, score=0.9, source="dense"),
        _make_chunk(c2, score=0.8, source="dense"),
    ]
    sparse = [
        _make_chunk(c2, score=10.0, source="sparse"),
        _make_chunk(c3, score=9.0, source="sparse"),
    ]

    fused = reciprocal_rank_fusion(dense, sparse, rrf_k=60, top_k=3)

    # c2 appears in both (ranks 2 and 1), so its RRF score beats single-list c1 and c3.
    assert [item.chunk_id for item in fused] == [c2, c1, c3]
    assert fused[0].retrieval_source == "hybrid"
    assert fused[0].dense_rank == 2
    assert fused[0].sparse_rank == 1
    assert math.isclose(fused[0].score, (1 / 62) + (1 / 61), rel_tol=1e-9)


def test_retrieval_metrics_and_suite():
    relevant = {"doc-1", "doc-2"}
    retrieved = ["doc-3", "doc-1", "doc-1", "doc-2"]

    assert recall_at_k(retrieved, relevant, 2) == 0.5
    assert recall_at_k(retrieved, relevant, 3) == 1.0
    assert precision_at_k(retrieved, relevant, 2) == 0.5
    assert reciprocal_rank(retrieved, relevant) == 0.5
    assert 0.0 < ndcg_at_k(retrieved, relevant, 3) < 1.0

    cases = [
        RetrievalEvalCase(
            case_id="q1",
            query="policy",
            relevant_ids={"doc-1"},
            forbidden_ids={"doc-secret"},
        )
    ]
    summary = evaluate_retrieval_suite(
        "test",
        lambda q, k: ["doc-1", "doc-secret"],
        cases,
        k=2,
    )
    assert summary.mean_recall_at_k == 1.0
    assert summary.mrr == 1.0
    assert summary.total_forbidden_leaks == 1
