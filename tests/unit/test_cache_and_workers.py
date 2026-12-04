import uuid
from datetime import UTC, datetime

import pytest
import redis
from celery.exceptions import Retry

from app.cache import InMemoryQueryCache, RedisQueryCache, build_query_cache_key
from app.generation.answer_service import AnswerResult
from app.generation.prompts import ConversationTurn
from app.ingestion.extractors.pdf import CorruptPDFError
from app.retrieval.context_builder import ContextCitation
from app.workers.tasks import process_ingestion_job_task


def _sample_answer_result(org_id: uuid.UUID) -> AnswerResult:
    doc_id = uuid.uuid4()
    version_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    return AnswerResult(
        question="What is the remote work policy?",
        answer="Employees may work remotely up to 3 days per week [1].",
        status="answered",
        answered=True,
        citations=[
            ContextCitation(
                citation_index=1,
                organization_id=org_id,
                document_id=doc_id,
                document_version_id=version_id,
                version_number=1,
                chunk_id=chunk_id,
                chunk_index=0,
                content_hash="abc123",
                document_title="Remote Policy",
                original_filename="policy.txt",
                file_type="txt",
                page_start=None,
                page_end=None,
                section_title="Remote Work",
                publication_status="published",
                relevance_score=0.92,
                excerpt="Employees may work remotely up to 3 days per week.",
            )
        ],
        retrieved_count=1,
        context_tokens=20,
        refusal_reason=None,
        provider="gemini",
        model="gemini-2.5-flash",
        used_fallback=False,
        prompt_tokens=100,
        completion_tokens=15,
    )


def test_build_query_cache_key_isolates_tenant_acl_epoch_and_filters() -> None:
    org_a = uuid.uuid4()
    org_b = uuid.uuid4()
    doc_1 = uuid.uuid4()
    doc_2 = uuid.uuid4()

    base_key = build_query_cache_key(
        organization_id=org_a,
        epoch=0,
        question="  What is   Annual Leave? ",
        allowed_document_ids=[doc_1, doc_2],
        document_ids=None,
        file_types=None,
        section_titles=None,
        include_historical=False,
        as_of=None,
        top_k=5,
        history=None,
    )
    normalized_same = build_query_cache_key(
        organization_id=org_a,
        epoch=0,
        question="what is annual leave?",
        allowed_document_ids=[doc_2, doc_1],
        document_ids=None,
        file_types=None,
        section_titles=None,
        include_historical=False,
        as_of=None,
        top_k=5,
        history=None,
    )
    assert base_key == normalized_same

    other_org = build_query_cache_key(
        organization_id=org_b,
        epoch=0,
        question="what is annual leave?",
        allowed_document_ids=[doc_1, doc_2],
        document_ids=None,
        file_types=None,
        section_titles=None,
        include_historical=False,
        as_of=None,
        top_k=5,
        history=None,
    )
    assert other_org != base_key

    other_acl = build_query_cache_key(
        organization_id=org_a,
        epoch=0,
        question="what is annual leave?",
        allowed_document_ids=[doc_1],
        document_ids=None,
        file_types=None,
        section_titles=None,
        include_historical=False,
        as_of=None,
        top_k=5,
        history=None,
    )
    assert other_acl != base_key

    wildcard_acl = build_query_cache_key(
        organization_id=org_a,
        epoch=0,
        question="what is annual leave?",
        allowed_document_ids=None,
        document_ids=None,
        file_types=None,
        section_titles=None,
        include_historical=False,
        as_of=None,
        top_k=5,
        history=None,
    )
    assert wildcard_acl != base_key

    bumped_epoch = build_query_cache_key(
        organization_id=org_a,
        epoch=1,
        question="what is annual leave?",
        allowed_document_ids=[doc_1, doc_2],
        document_ids=None,
        file_types=None,
        section_titles=None,
        include_historical=False,
        as_of=None,
        top_k=5,
        history=None,
    )
    assert bumped_epoch != base_key

    with_history = build_query_cache_key(
        organization_id=org_a,
        epoch=0,
        question="what is annual leave?",
        allowed_document_ids=[doc_1, doc_2],
        document_ids=None,
        file_types=["pdf"],
        section_titles=None,
        include_historical=True,
        as_of=datetime(2026, 1, 1, tzinfo=UTC),
        top_k=3,
        history=[ConversationTurn(role="user", content="prior turn")],
    )
    assert with_history != base_key


def test_in_memory_query_cache_roundtrip_and_invalidation() -> None:
    cache = InMemoryQueryCache()
    org_id = uuid.uuid4()
    result = _sample_answer_result(org_id)

    epoch_0 = cache.get_epoch(org_id)
    assert epoch_0 == 0
    key_0 = build_query_cache_key(
        organization_id=org_id,
        epoch=epoch_0,
        question=result.question,
        allowed_document_ids=None,
        document_ids=None,
        file_types=None,
        section_titles=None,
        include_historical=False,
        as_of=None,
        top_k=5,
        history=None,
    )
    cache.set_answer(key_0, result, ttl_seconds=60)

    loaded = cache.get_answer(key_0)
    assert loaded is not None
    assert loaded.answer == result.answer
    assert loaded.citations[0].document_id == result.citations[0].document_id
    assert loaded.citations[0].relevance_score == pytest.approx(0.92)

    epoch_1 = cache.invalidate_organization(org_id)
    assert epoch_1 == 1
    assert cache.get_epoch(org_id) == 1
    key_1 = build_query_cache_key(
        organization_id=org_id,
        epoch=epoch_1,
        question=result.question,
        allowed_document_ids=None,
        document_ids=None,
        file_types=None,
        section_titles=None,
        include_historical=False,
        as_of=None,
        top_k=5,
        history=None,
    )
    assert cache.get_answer(key_1) is None


class _FailingRedisClient:
    def get(self, key: str) -> bytes | None:
        del key
        raise redis.exceptions.ConnectionError("redis down")

    def incr(self, key: str) -> int:
        del key
        raise redis.exceptions.ConnectionError("redis down")

    def setex(self, key: str, time: int, value: str) -> bool:
        del key, time, value
        raise redis.exceptions.ConnectionError("redis down")


def test_redis_query_cache_fails_open_on_redis_error() -> None:
    org_id = uuid.uuid4()
    cache = RedisQueryCache(_FailingRedisClient())  # type: ignore[arg-type]

    assert cache.get_epoch(org_id) == 0
    assert cache.invalidate_organization(org_id) == 0
    assert cache.get_answer("rag:qa:missing") is None
    cache.set_answer("rag:qa:missing", _sample_answer_result(org_id))


def test_process_ingestion_job_task_permanent_error_does_not_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_id = uuid.uuid4()
    org_id = uuid.uuid4()
    dead_letters: list[dict[str, object]] = []

    def _fail_permanent(**kwargs: object) -> dict[str, object]:
        del kwargs
        raise CorruptPDFError("broken xref table")

    def _capture_dead_letter(**kwargs: object) -> None:
        dead_letters.append(kwargs)

    monkeypatch.setattr("app.workers.tasks.execute_ingestion_job", _fail_permanent)
    monkeypatch.setattr(
        "app.workers.tasks._record_dead_letter_event",
        _capture_dead_letter,
    )

    process_ingestion_job_task.push_request(retries=0)
    try:
        outcome = process_ingestion_job_task.run(str(job_id), str(org_id))
    finally:
        process_ingestion_job_task.pop_request()

    assert outcome["status"] == "failed"
    assert outcome["permanent_error"] == "broken xref table"
    assert len(dead_letters) == 1
    assert dead_letters[0]["job_id"] == job_id
    assert dead_letters[0]["organization_id"] == org_id


def test_process_ingestion_job_task_transient_error_retries_and_dead_letters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_id = uuid.uuid4()
    org_id = uuid.uuid4()
    dead_letters: list[dict[str, object]] = []
    retry_calls: list[tuple[Exception, int]] = []

    def _fail_transient(**kwargs: object) -> dict[str, object]:
        del kwargs
        raise RuntimeError("temporary vector store timeout")

    def _capture_dead_letter(**kwargs: object) -> None:
        dead_letters.append(kwargs)

    def _fake_retry(
        self: object,
        *,
        exc: Exception,
        countdown: int,
    ) -> Retry:
        del self
        retry_calls.append((exc, countdown))
        raise Retry(exc=exc, when=countdown)

    monkeypatch.setattr("app.workers.tasks.execute_ingestion_job", _fail_transient)
    monkeypatch.setattr(
        "app.workers.tasks._record_dead_letter_event",
        _capture_dead_letter,
    )
    monkeypatch.setattr(process_ingestion_job_task, "retry", _fake_retry.__get__(process_ingestion_job_task))

    process_ingestion_job_task.push_request(retries=0)
    try:
        with pytest.raises(Retry):
            process_ingestion_job_task.run(str(job_id), str(org_id))
    finally:
        process_ingestion_job_task.pop_request()

    assert len(retry_calls) == 1
    assert retry_calls[0][1] == 5
    assert dead_letters == []

    process_ingestion_job_task.push_request(retries=3)
    try:
        with pytest.raises(RuntimeError, match="temporary vector store timeout"):
            process_ingestion_job_task.run(str(job_id), str(org_id))
    finally:
        process_ingestion_job_task.pop_request()

    assert len(dead_letters) == 1
    assert dead_letters[0]["error_message"] == "temporary vector store timeout"
