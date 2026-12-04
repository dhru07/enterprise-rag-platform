import uuid

import pytest

from app.ingestion.chunking.tokenizer import WhitespaceTokenCounter
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.reranker import (
    CallableReranker,
    FlashRankReranker,
    NoOpReranker,
)
from app.retrieval.schemas import RetrievedChunk


def _chunk(
    content: str,
    *,
    score: float = 0.5,
    doc_id: uuid.UUID | None = None,
    version_id: uuid.UUID | None = None,
    content_hash: str | None = None,
    chunk_index: int = 0,
    page_start: int | None = 1,
    section_title: str | None = "Policy",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        document_id=doc_id or uuid.uuid4(),
        document_version_id=version_id or uuid.uuid4(),
        version_number=1,
        chunk_index=chunk_index,
        content=content,
        content_hash=content_hash or f"hash-{uuid.uuid4().hex}",
        document_title="Enterprise Handbook",
        original_filename="handbook.pdf",
        file_type="pdf",
        page_start=page_start,
        page_end=page_start,
        section_title=section_title,
        publication_status="published",
        score=score,
        retrieval_source="hybrid",
    )


def test_noop_reranker_preserves_order_and_respects_top_k():
    c1 = _chunk("first chunk", score=0.9)
    c2 = _chunk("second chunk", score=0.7)

    reranked = NoOpReranker().rerank("query", [c1, c2], top_k=1)

    assert len(reranked) == 1
    assert reranked[0].chunk.chunk_id == c1.chunk_id
    assert reranked[0].rerank_score == 0.9
    assert reranked[0].final_rank == 1
    assert reranked[0].reranker_model == "noop"


def test_callable_reranker_reorders_and_validates_scores():
    c1 = _chunk("server reboot procedure", score=0.8)
    c2 = _chunk("annual leave policy grants 25 days", score=0.6)

    reranker = CallableReranker(
        score_fn=lambda q, passages: [
            0.95 if "leave" in p else 0.1 for p in passages
        ]
    )
    reranked = reranker.rerank("annual leave", [c1, c2])

    assert [r.chunk.chunk_id for r in reranked] == [c2.chunk_id, c1.chunk_id]
    assert reranked[0].rerank_score == 0.95
    assert reranked[0].final_rank == 1

    bad_reranker = CallableReranker(score_fn=lambda q, p: [0.5])
    with pytest.raises(ValueError, match="Expected 2 rerank scores"):
        bad_reranker.rerank("annual leave", [c1, c2])


def test_flashrank_reranker_with_mocked_and_real_onnx_model():
    class _FakeRanker:
        def rerank(self, request):
            return [
                {"id": 1, "text": request.passages[1]["text"], "score": 0.92},
                {"id": 0, "text": request.passages[0]["text"], "score": 0.12},
            ]

    c1 = _chunk("unrelated text")
    c2 = _chunk("exact answer text")

    mocked = FlashRankReranker(ranker=_FakeRanker())
    res = mocked.rerank("query", [c1, c2], top_k=1)
    assert len(res) == 1
    assert res[0].chunk.chunk_id == c2.chunk_id
    assert res[0].rerank_score == 0.92

    # Real ONNX inference using warmed local ms-marco-MiniLM-L-12-v2 cache.
    real_reranker = FlashRankReranker(
        model_name="ms-marco-MiniLM-L-12-v2",
        cache_dir="/tmp/flashrank",
    )
    leave_chunk = _chunk("Full-time employees receive 25 days of paid annual leave.")
    noise_chunk = _chunk("Configure PostgreSQL TCP port 5433 for local development.")
    real_res = real_reranker.rerank(
        "How many days of annual leave do employees get?",
        [noise_chunk, leave_chunk],
    )
    assert real_res[0].chunk.chunk_id == leave_chunk.chunk_id
    assert real_res[0].rerank_score > real_res[1].rerank_score


def test_context_builder_no_answer_gate():
    builder = ContextBuilder(
        min_top_score=0.5,
        min_chunk_score=0.2,
        tokenizer=WhitespaceTokenCounter(),
    )

    empty = builder.build([])
    assert empty.should_answer is False
    assert empty.refusal_reason == "no_evidence_retrieved"

    low_relevance = builder.build([_chunk("weak match", score=0.35)])
    assert low_relevance.should_answer is False
    assert low_relevance.refusal_reason == "below_relevance_threshold"
    assert low_relevance.dropped_low_relevance == 1


def test_context_builder_deduplicates_caps_and_enforces_budget():
    doc_id = uuid.uuid4()
    version_id = uuid.uuid4()

    c_best = _chunk(
        "Employees receive twenty five days of annual leave every calendar year.",
        score=0.95,
        doc_id=doc_id,
        version_id=version_id,
        content_hash="same-hash",
    )
    c_exact_dup = _chunk(
        "Employees receive twenty five days of annual leave every calendar year.",
        score=0.90,
        doc_id=doc_id,
        version_id=version_id,
        content_hash="same-hash",
    )
    c_overlap_dup = _chunk(
        "Employees receive twenty five days of annual leave every calendar year plus holidays.",
        score=0.85,
        doc_id=doc_id,
        version_id=version_id,
    )
    c_second_distinct = _chunk(
        "Unused leave up to five days rolls over into Q1 of next year.",
        score=0.80,
        doc_id=doc_id,
        version_id=version_id,
        section_title="Carryover",
    )
    c_third_capped = _chunk(
        "Sick leave is tracked separately from annual leave balances.",
        score=0.75,
        doc_id=doc_id,
        version_id=version_id,
        section_title="Sick Leave",
    )
    c_low_tail = _chunk(
        "Low relevance noise.",
        score=0.02,
    )

    builder = ContextBuilder(
        max_context_tokens=200,
        min_top_score=0.5,
        min_chunk_score=0.1,
        max_overlap_ratio=0.75,
        max_chunks_per_document=2,
        tokenizer=WhitespaceTokenCounter(),
    )

    assembled = builder.build([
        c_best,
        c_exact_dup,
        c_overlap_dup,
        c_second_distinct,
        c_third_capped,
        c_low_tail,
    ])

    assert assembled.should_answer is True
    assert assembled.refusal_reason is None
    assert len(assembled.citations) == 2
    assert assembled.dropped_duplicates == 2
    assert assembled.dropped_per_doc_cap == 1
    assert assembled.dropped_low_relevance == 1
    assert assembled.total_tokens <= 200
    assert "[1] Document: Enterprise Handbook" in assembled.context_text
    assert "[2] Document: Enterprise Handbook" in assembled.context_text
    assert assembled.citations[0].chunk_id == c_best.chunk_id
    assert assembled.citations[1].chunk_id == c_second_distinct.chunk_id


def test_context_builder_drops_chunks_exceeding_token_budget():
    c1 = _chunk("one two three four five six seven eight", score=0.9)
    c2 = _chunk(" ".join(f"extra{i}" for i in range(40)), score=0.8)

    builder = ContextBuilder(
        max_context_tokens=30,
        min_top_score=0.5,
        min_chunk_score=0.1,
        tokenizer=WhitespaceTokenCounter(),
    )

    assembled = builder.build([c1, c2])

    assert assembled.should_answer is True
    assert len(assembled.citations) == 1
    assert assembled.dropped_token_budget == 1
    assert assembled.total_tokens <= 30
