import contextlib
import io
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import pytest
import redis
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sqlalchemy import delete, select

from app.api.dependencies import (
    get_db_session,
    get_embedding_client,
    get_llm_client,
    get_rate_limiter,
    get_reranker,
    get_storage_backend,
    get_vector_store,
)
from app.auth import InMemoryRateLimiter, register_user
from app.cache import RedisQueryCache, build_query_cache_key
from app.core.config import get_settings
from app.database.models.audit_log import AuditLog
from app.database.models.document import Document
from app.database.models.document_chunk import DocumentChunkRecord
from app.database.models.document_extraction import DocumentExtraction
from app.database.models.document_permission import DocumentPermission
from app.database.models.document_version import DocumentVersion
from app.database.models.ingestion_job import IngestionJob
from app.database.models.membership import OrganizationMembership
from app.database.models.organization import Organization
from app.database.models.user import User
from app.generation import LLMResponse
from app.generation.answer_service import AnswerResult
from app.ingestion.pipeline import create_ingestion_upload
from app.ingestion.storage_backends.local import LocalStorageBackend
from app.ingestion.vector_store import QdrantVectorStore
from app.main import app
from app.retrieval import FlashRankReranker
from app.services.document_publication_service import schedule_document_version
from app.workers import (
    activate_due_scheduled_versions,
    execute_ingestion_job,
    recover_stale_ingestion_jobs,
)
from evaluation.benchmarks.runner import DeterministicEvalEmbeddingClient


class _CountingStubLLM:
    provider_name = "gemini"
    model_name = "gemini-2.5-flash"

    def __init__(self) -> None:
        self.call_count = 0

    def generate(self, *, system_prompt, messages, **kwargs):
        del system_prompt, kwargs
        self.call_count += 1
        last_msg = messages[-1]["content"]
        if "30 annual leave days" in last_msg:
            return LLMResponse(
                text="Updated policy grants 30 annual leave days [1].",
                provider=self.provider_name,
                model=self.model_name,
                prompt_tokens=80,
                completion_tokens=10,
                total_tokens=90,
            )
        if "25 annual leave days" in last_msg:
            return LLMResponse(
                text="Acme employees receive 25 annual leave days [1].",
                provider=self.provider_name,
                model=self.model_name,
                prompt_tokens=80,
                completion_tokens=10,
                total_tokens=90,
            )
        return LLMResponse(
            text="I cannot answer this question based on the authorized organizational documents available to me.",
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=60,
            completion_tokens=15,
            total_tokens=75,
        )


def _cleanup_org_data(
    db_session_factory,
    *,
    org_ids: list[uuid.UUID],
    user_ids: list[uuid.UUID],
    redis_client: redis.Redis | None = None,
) -> None:
    if redis_client is not None:
        for org_id in org_ids:
            for key in redis_client.scan_iter(match=f"rag:*:org:{org_id}*"):
                redis_client.delete(key)

    with db_session_factory() as session, session.begin():
        for org_id in org_ids:
            doc_ids = session.scalars(
                select(Document.id).where(Document.organization_id == org_id)
            ).all()
            if doc_ids:
                version_ids = session.scalars(
                    select(DocumentVersion.id).where(
                        DocumentVersion.document_id.in_(doc_ids)
                    )
                ).all()
                if version_ids:
                    session.execute(
                        delete(DocumentChunkRecord).where(
                            DocumentChunkRecord.document_version_id.in_(version_ids)
                        )
                    )
                    session.execute(
                        delete(DocumentExtraction).where(
                            DocumentExtraction.document_version_id.in_(version_ids)
                        )
                    )
                    session.execute(
                        delete(IngestionJob).where(
                            IngestionJob.document_version_id.in_(version_ids)
                        )
                    )
                    session.execute(
                        delete(DocumentVersion).where(
                            DocumentVersion.id.in_(version_ids)
                        )
                    )
                session.execute(
                    delete(DocumentPermission).where(
                        DocumentPermission.document_id.in_(doc_ids)
                    )
                )
                session.execute(delete(Document).where(Document.id.in_(doc_ids)))
        if org_ids or user_ids:
            session.execute(
                delete(AuditLog).where(
                    (AuditLog.organization_id.in_(org_ids))
                    | (AuditLog.actor_user_id.in_(user_ids))
                )
            )
        if org_ids:
            session.execute(
                delete(OrganizationMembership).where(
                    OrganizationMembership.organization_id.in_(org_ids)
                )
            )
            session.execute(
                delete(Organization).where(Organization.id.in_(org_ids))
            )
        if user_ids:
            session.execute(delete(User).where(User.id.in_(user_ids)))


def test_redis_query_cache_live_isolation_and_epoch_invalidation() -> None:
    settings = get_settings()
    client = redis.Redis.from_url(settings.redis_url, decode_responses=False)
    cache = RedisQueryCache(client)

    org_a = uuid.uuid4()
    org_b = uuid.uuid4()
    doc_a = uuid.uuid4()
    doc_b = uuid.uuid4()

    answer = AnswerResult(
        question="What is PTO?",
        answer="PTO is 20 days [1].",
        status="answered",
        answered=True,
        citations=[],
        retrieved_count=1,
        context_tokens=10,
        refusal_reason=None,
        provider="gemini",
        model="gemini-2.5-flash",
        used_fallback=False,
        prompt_tokens=20,
        completion_tokens=10,
    )

    try:
        key_a = build_query_cache_key(
            organization_id=org_a,
            epoch=cache.get_epoch(org_a),
            question="What is PTO?",
            allowed_document_ids=[doc_a],
            document_ids=None,
            file_types=None,
            section_titles=None,
            include_historical=False,
            as_of=None,
            top_k=5,
            history=None,
        )
        key_b = build_query_cache_key(
            organization_id=org_b,
            epoch=cache.get_epoch(org_b),
            question="What is PTO?",
            allowed_document_ids=[doc_a],
            document_ids=None,
            file_types=None,
            section_titles=None,
            include_historical=False,
            as_of=None,
            top_k=5,
            history=None,
        )
        key_a_other_acl = build_query_cache_key(
            organization_id=org_a,
            epoch=cache.get_epoch(org_a),
            question="What is PTO?",
            allowed_document_ids=[doc_b],
            document_ids=None,
            file_types=None,
            section_titles=None,
            include_historical=False,
            as_of=None,
            top_k=5,
            history=None,
        )

        cache.set_answer(key_a, answer, ttl_seconds=60)
        assert cache.get_answer(key_a) is not None
        assert cache.get_answer(key_b) is None
        assert cache.get_answer(key_a_other_acl) is None

        new_epoch_a = cache.invalidate_organization(org_a)
        assert new_epoch_a == 1
        assert cache.get_epoch(org_b) == 0

        key_a_after_bump = build_query_cache_key(
            organization_id=org_a,
            epoch=cache.get_epoch(org_a),
            question="What is PTO?",
            allowed_document_ids=[doc_a],
            document_ids=None,
            file_types=None,
            section_titles=None,
            include_historical=False,
            as_of=None,
            top_k=5,
            history=None,
        )
        assert cache.get_answer(key_a_after_bump) is None
    finally:
        for org_id in (org_a, org_b):
            for key in client.scan_iter(match=f"rag:*:org:{org_id}*"):
                client.delete(key)


@pytest.fixture
def celery_cache_api_env(db_session_factory, tmp_path):
    settings = get_settings()
    collection_name = f"test_cache_celery_{uuid.uuid4().hex}"
    qdrant_client = QdrantClient(url=settings.qdrant_url)
    redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=False)
    embedder = DeterministicEvalEmbeddingClient()
    vector_store = QdrantVectorStore(
        url=settings.qdrant_url,
        collection_name=collection_name,
        dimensions=embedder.dimensions,
        client=qdrant_client,
    )
    storage = LocalStorageBackend(root=tmp_path / "celery_cache_storage")
    llm = _CountingStubLLM()
    reranker = FlashRankReranker(
        model_name="ms-marco-MiniLM-L-12-v2",
        cache_dir="/tmp/flashrank",
    )

    def _override_db():
        with db_session_factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_storage_backend] = lambda: storage
    app.dependency_overrides[get_embedding_client] = lambda: embedder
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_reranker] = lambda: reranker
    app.dependency_overrides[get_llm_client] = lambda: llm
    app.dependency_overrides[get_rate_limiter] = lambda: InMemoryRateLimiter()

    created_orgs: list[uuid.UUID] = []
    created_users: list[uuid.UUID] = []

    try:
        yield {
            "session_factory": db_session_factory,
            "storage": storage,
            "embedder": embedder,
            "vector_store": vector_store,
            "qdrant_client": qdrant_client,
            "collection_name": collection_name,
            "redis_client": redis_client,
            "llm": llm,
            "created_orgs": created_orgs,
            "created_users": created_users,
        }
    finally:
        app.dependency_overrides.clear()
        with contextlib.suppress(Exception):
            qdrant_client.delete_collection(collection_name)
        _cleanup_org_data(
            db_session_factory,
            org_ids=created_orgs,
            user_ids=created_users,
            redis_client=redis_client,
        )


@pytest.mark.asyncio
async def test_api_ask_cache_hit_and_mutation_invalidation(
    celery_cache_api_env,
) -> None:
    env = celery_cache_api_env
    session_factory = env["session_factory"]
    llm: _CountingStubLLM = env["llm"]
    redis_client: redis.Redis = env["redis_client"]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        email = f"cache-{uuid.uuid4().hex}@acme.test"
        reg_res = await client.post(
            "/auth/register",
            json={
                "email": email,
                "password": "StrongPassword123!",
                "full_name": "Cache Tester",
            },
        )
        assert reg_res.status_code == 201
        user_id = uuid.UUID(reg_res.json()["id"])
        env["created_users"].append(user_id)

        login_res = await client.post(
            "/auth/login",
            json={"email": email, "password": "StrongPassword123!"},
        )
        token = login_res.json()["access_token"]

        org_res = await client.post(
            "/organizations",
            json={"name": "Cache Corp", "slug": f"cache-{uuid.uuid4().hex[:8]}"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert org_res.status_code == 201
        org_id = org_res.json()["id"]
        env["created_orgs"].append(uuid.UUID(org_id))

        headers = {
            "Authorization": f"Bearer {token}",
            "X-Organization-Id": org_id,
        }

        doc_res = await client.post(
            "/documents",
            json={"title": "Leave Policy", "visibility": "organization"},
            headers=headers,
        )
        assert doc_res.status_code == 201
        doc_id = doc_res.json()["id"]

        up1 = await client.post(
            f"/documents/{doc_id}/versions?async_ingest=false",
            files={"file": ("leave.txt", b"Acme employees receive 25 annual leave days.", "text/plain")},
            headers=headers,
        )
        assert up1.status_code == 201
        v1_id = up1.json()["version"]["id"]

        pub1 = await client.post(
            f"/documents/versions/{v1_id}/publish",
            headers=headers,
        )
        assert pub1.status_code == 200

        ask1 = await client.post(
            "/ask",
            json={"question": "How many annual leave days do Acme employees receive?"},
            headers=headers,
        )
        assert ask1.status_code == 200
        assert ask1.json()["answered"] is True
        assert "25 annual leave days" in ask1.json()["answer"]
        assert llm.call_count == 1

        ask2 = await client.post(
            "/ask",
            json={"question": "How many annual leave days do Acme employees receive?"},
            headers=headers,
        )
        assert ask2.status_code == 200
        assert ask2.json()["answer"] == ask1.json()["answer"]
        assert llm.call_count == 1

        with session_factory() as session:
            audit_rows = session.scalars(
                select(AuditLog)
                .where(
                    AuditLog.organization_id == uuid.UUID(org_id),
                    AuditLog.action == "qa.ask",
                )
                .order_by(AuditLog.created_at.asc())
            ).all()
            assert [row.details["cache_hit"] for row in audit_rows] == [False, True]

        # Publishing a new version bumps the org epoch, invalidating prior Q&A entries.
        up2 = await client.post(
            f"/documents/{doc_id}/versions?async_ingest=false",
            files={"file": ("leave_v2.txt", b"Acme employees receive 30 annual leave days.", "text/plain")},
            headers=headers,
        )
        assert up2.status_code == 201
        v2_id = up2.json()["version"]["id"]

        epoch_before = RedisQueryCache(redis_client).get_epoch(uuid.UUID(org_id))
        pub2 = await client.post(
            f"/documents/versions/{v2_id}/publish",
            headers=headers,
        )
        assert pub2.status_code == 200
        epoch_after = RedisQueryCache(redis_client).get_epoch(uuid.UUID(org_id))
        assert epoch_after == epoch_before + 1

        ask3 = await client.post(
            "/ask",
            json={"question": "How many annual leave days do Acme employees receive?"},
            headers=headers,
        )
        assert ask3.status_code == 200
        assert "30 annual leave days" in ask3.json()["answer"]
        assert llm.call_count == 2


@pytest.mark.asyncio
async def test_async_upload_dispatches_task_and_worker_executes_job(
    celery_cache_api_env,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = celery_cache_api_env
    session_factory = env["session_factory"]
    dispatched: list[tuple[str, str | None]] = []

    def _capture_delay(job_id: str, organization_id: str | None = None) -> None:
        dispatched.append((job_id, organization_id))

    monkeypatch.setattr(
        "app.api.routes.documents.process_ingestion_job_task.delay",
        _capture_delay,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        email = f"async-{uuid.uuid4().hex}@acme.test"
        reg_res = await client.post(
            "/auth/register",
            json={
                "email": email,
                "password": "StrongPassword123!",
                "full_name": "Async Tester",
            },
        )
        user_id = uuid.UUID(reg_res.json()["id"])
        env["created_users"].append(user_id)

        login_res = await client.post(
            "/auth/login",
            json={"email": email, "password": "StrongPassword123!"},
        )
        token = login_res.json()["access_token"]

        org_res = await client.post(
            "/organizations",
            json={"name": "Async Corp", "slug": f"async-{uuid.uuid4().hex[:8]}"},
            headers={"Authorization": f"Bearer {token}"},
        )
        org_id = org_res.json()["id"]
        env["created_orgs"].append(uuid.UUID(org_id))

        headers = {
            "Authorization": f"Bearer {token}",
            "X-Organization-Id": org_id,
        }
        doc_res = await client.post(
            "/documents",
            json={"title": "Async Guide", "visibility": "organization"},
            headers=headers,
        )
        doc_id = doc_res.json()["id"]

        up_res = await client.post(
            f"/documents/{doc_id}/versions?async_ingest=true",
            files={"file": ("guide.txt", b"Background Celery worker ingestion guide.", "text/plain")},
            headers=headers,
        )
        assert up_res.status_code == 202
        body = up_res.json()
        assert body["job"]["status"] == "queued"
        assert body["version"]["processing_status"] == "pending"
        assert dispatched == [(body["job"]["id"], org_id)]

        worker_result = execute_ingestion_job(
            job_id=uuid.UUID(body["job"]["id"]),
            organization_id=uuid.UUID(org_id),
            session_factory=session_factory,
            storage=env["storage"],
            embedding_client=env["embedder"],
            vector_store=env["vector_store"],
        )
        assert worker_result["status"] == "completed"

        job_res = await client.get(
            f"/documents/jobs/{body['job']['id']}",
            headers=headers,
        )
        assert job_res.status_code == 200
        assert job_res.json()["status"] == "completed"

    with session_factory() as session:
        chunks = session.scalars(
            select(DocumentChunkRecord).where(
                DocumentChunkRecord.document_version_id
                == uuid.UUID(body["version"]["id"])
            )
        ).all()
        assert len(chunks) >= 1


def test_activate_due_scheduled_versions_and_cache_invalidation(
    celery_cache_api_env,
) -> None:
    env = celery_cache_api_env
    session_factory = env["session_factory"]
    storage = env["storage"]
    embedder = env["embedder"]
    vector_store = env["vector_store"]
    redis_client = env["redis_client"]
    query_cache = RedisQueryCache(redis_client)

    with session_factory() as session:
        owner = register_user(
            session,
            email=f"sched-{uuid.uuid4().hex}@acme.test",
            password="StrongPassword123!",
        )
        env["created_users"].append(owner.id)
        with session.begin():
            org = Organization(
                name="Sched Corp",
                slug=f"sched-{uuid.uuid4().hex[:8]}",
            )
            session.add(org)
            session.flush()
            session.add(
                OrganizationMembership(
                    organization_id=org.id,
                    user_id=owner.id,
                    role="admin",
                )
            )
            doc = Document(
                organization_id=org.id,
                title="Scheduled Policy",
                status="active",
                visibility="organization",
                created_by=owner.id,
            )
            session.add(doc)
            session.flush()
            org_id = org.id
            doc_id = doc.id
            owner_id = owner.id
        env["created_orgs"].append(org_id)

        _, job = create_ingestion_upload(
            session,
            storage=storage,
            organization_id=org_id,
            document_id=doc_id,
            uploaded_by=owner_id,
            filename="scheduled.txt",
            file=io.BytesIO(b"Scheduled release effective next window."),
        )

    execute_ingestion_job(
        job_id=job.id,
        organization_id=org_id,
        session_factory=session_factory,
        storage=storage,
        embedding_client=embedder,
        vector_store=vector_store,
    )

    effective_at = datetime.now(UTC) + timedelta(minutes=5)
    with session_factory() as sched_session:
        scheduled = schedule_document_version(
            sched_session,
            job.document_version_id,
            effective_from=effective_at,
        )
        assert scheduled.publication_status == "scheduled"

    epoch_before = query_cache.get_epoch(org_id)
    activated = activate_due_scheduled_versions(
        session_factory=session_factory,
        vector_store=vector_store,
        query_cache=query_cache,
        now=effective_at + timedelta(seconds=10),
    )
    assert activated == 1
    assert query_cache.get_epoch(org_id) == epoch_before + 1

    with session_factory() as session:
        refreshed = session.scalar(
            select(DocumentVersion).where(
                DocumentVersion.id == job.document_version_id
            )
        )
        assert refreshed is not None
        assert refreshed.publication_status == "published"

    points, _ = env["qdrant_client"].scroll(
        collection_name=env["collection_name"],
        scroll_filter=Filter(
            must=[
                FieldCondition(
                    key="document_version_id",
                    match=MatchValue(value=str(job.document_version_id)),
                )
            ]
        ),
        with_payload=True,
        limit=10,
    )
    assert len(points) >= 1
    assert all(p.payload["publication_status"] == "published" for p in points)


def test_recover_stale_ingestion_jobs_and_retry(
    celery_cache_api_env,
) -> None:
    env = celery_cache_api_env
    session_factory = env["session_factory"]
    storage = env["storage"]
    embedder = env["embedder"]
    vector_store = env["vector_store"]

    with session_factory() as session:
        owner = register_user(
            session,
            email=f"stale-{uuid.uuid4().hex}@acme.test",
            password="StrongPassword123!",
        )
        env["created_users"].append(owner.id)
        with session.begin():
            org = Organization(
                name="Stale Corp",
                slug=f"stale-{uuid.uuid4().hex[:8]}",
            )
            session.add(org)
            session.flush()
            session.add(
                OrganizationMembership(
                    organization_id=org.id,
                    user_id=owner.id,
                    role="admin",
                )
            )
            doc = Document(
                organization_id=org.id,
                title="Stale Doc",
                status="active",
                visibility="organization",
                created_by=owner.id,
            )
            session.add(doc)
            session.flush()
            org_id = org.id
            doc_id = doc.id
            owner_id = owner.id
        env["created_orgs"].append(org_id)

        version, job = create_ingestion_upload(
            session,
            storage=storage,
            organization_id=org_id,
            document_id=doc_id,
            uploaded_by=owner_id,
            filename="stale.txt",
            file=io.BytesIO(b"Document rescued after simulated worker crash."),
        )

        now = datetime.now(UTC)
        with session.begin():
            db_job = session.scalar(
                select(IngestionJob).where(IngestionJob.id == job.id)
            )
            db_version = session.scalar(
                select(DocumentVersion).where(DocumentVersion.id == version.id)
            )
            assert db_job is not None and db_version is not None
            db_job.status = "processing"
            db_job.started_at = now - timedelta(seconds=900)
            db_job.attempts = 1
            db_version.processing_status = "processing"

    recovered = recover_stale_ingestion_jobs(
        session_factory=session_factory,
        stale_after_seconds=600,
        now=now,
    )
    assert recovered == [job.id]

    with session_factory() as session:
        recovered_job = session.scalar(
            select(IngestionJob).where(IngestionJob.id == job.id)
        )
        assert recovered_job is not None
        assert recovered_job.status == "failed"
        audit_row = session.scalar(
            select(AuditLog).where(
                AuditLog.resource_id == job.id,
                AuditLog.action == "ingestion.job_recovered_stale",
            )
        )
        assert audit_row is not None

    rerun = execute_ingestion_job(
        job_id=job.id,
        organization_id=org_id,
        session_factory=session_factory,
        storage=storage,
        embedding_client=embedder,
        vector_store=vector_store,
    )
    assert rerun["status"] == "completed"
    assert rerun["attempts"] == 2
