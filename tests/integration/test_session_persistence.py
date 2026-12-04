import uuid

import httpx
import pytest
from qdrant_client import QdrantClient
from sqlalchemy import delete, select
from sqlalchemy.orm import sessionmaker

from app.api.dependencies import (
    get_db_session,
    get_embedding_client,
    get_llm_client,
    get_rate_limiter,
    get_reranker,
    get_storage_backend,
    get_vector_store,
)
from app.auth import InMemoryRateLimiter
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
from app.database.postgres import SessionLocal
from app.generation import LLMResponse
from app.ingestion.storage_backends.local import LocalStorageBackend
from app.ingestion.vector_store import QdrantVectorStore
from app.main import app
from app.retrieval import FlashRankReranker
from evaluation.benchmarks.runner import DeterministicEvalEmbeddingClient


def test_production_session_local_disables_expire_on_commit() -> None:
    assert SessionLocal.kw.get("expire_on_commit") is False


@pytest.mark.asyncio
async def test_api_commits_org_and_doc_even_with_expire_on_commit_true(
    test_engine,
) -> None:
    """Ensure get_current_user/require_org_membership never leave uncommitted txns."""
    strict_session_factory = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=True,
    )

    def _override_db():
        with strict_session_factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = _override_db
    created_emails: list[str] = []
    created_org_ids: list[uuid.UUID] = []

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            email = f"commit-check-{uuid.uuid4().hex}@acme.test"
            created_emails.append(email)
            reg = await client.post(
                "/auth/register",
                json={"email": email, "password": "StrongPassword123!"},
            )
            assert reg.status_code == 201

            login = await client.post(
                "/auth/login",
                json={"email": email, "password": "StrongPassword123!"},
            )
            token = login.json()["access_token"]
            auth_headers = {"Authorization": f"Bearer {token}"}

            org_res = await client.post(
                "/organizations",
                json={
                    "name": "Persistent Org",
                    "slug": f"persist-{uuid.uuid4().hex[:8]}",
                },
                headers=auth_headers,
            )
            assert org_res.status_code == 201
            org_id = org_res.json()["id"]
            created_org_ids.append(uuid.UUID(org_id))

            list_orgs = await client.get("/organizations", headers=auth_headers)
            assert list_orgs.status_code == 200
            assert [o["id"] for o in list_orgs.json()] == [org_id]

            doc_res = await client.post(
                "/documents",
                json={"title": "Persisted Doc", "visibility": "organization"},
                headers={**auth_headers, "X-Organization-ID": org_id},
            )
            assert doc_res.status_code == 201
            doc_id = doc_res.json()["id"]

            list_docs = await client.get(
                "/documents",
                headers={**auth_headers, "X-Organization-ID": org_id},
            )
            assert list_docs.status_code == 200
            assert [d["id"] for d in list_docs.json()] == [doc_id]
    finally:
        app.dependency_overrides.clear()
        with strict_session_factory() as cleanup_session, cleanup_session.begin():
            user_ids = list(
                cleanup_session.scalars(
                    select(User.id).where(User.email.in_(created_emails))
                ).all()
            )
            if created_org_ids:
                cleanup_session.execute(
                    delete(Document).where(
                        Document.organization_id.in_(created_org_ids)
                    )
                )
            if created_org_ids or user_ids:
                cleanup_session.execute(
                    delete(AuditLog).where(
                        (AuditLog.organization_id.in_(created_org_ids))
                        | (AuditLog.actor_user_id.in_(user_ids))
                    )
                )
            if created_org_ids:
                cleanup_session.execute(
                    delete(OrganizationMembership).where(
                        OrganizationMembership.organization_id.in_(
                            created_org_ids
                        )
                    )
                )
                cleanup_session.execute(
                    delete(Organization).where(
                        Organization.id.in_(created_org_ids)
                    )
                )
            if user_ids:
                cleanup_session.execute(
                    delete(User).where(User.id.in_(user_ids))
                )


class _IsolationStubLLM:
    provider_name = "gemini"
    model_name = "gemini-2.5-flash"

    def generate(self, *, system_prompt, messages, **kwargs):
        del system_prompt, kwargs
        text = messages[-1]["content"]
        if "25 annual leave days" in text:
            return LLMResponse(
                text="Acme grants 25 annual leave days [1].",
                provider=self.provider_name,
                model=self.model_name,
                prompt_tokens=60,
                completion_tokens=10,
                total_tokens=70,
            )
        return LLMResponse(
            text="I cannot answer this question based on the authorized organizational documents available to me.",
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=40,
            completion_tokens=15,
            total_tokens=55,
        )


@pytest.mark.asyncio
async def test_cross_account_org_doc_isolation_and_relogin_persistence(
    db_session_factory,
    tmp_path,
) -> None:
    """Verify orgs & docs persist across re-login and stay strictly isolated per account."""
    settings = get_settings()
    collection_name = f"test_isolation_{uuid.uuid4().hex}"
    qdrant_client = QdrantClient(url=settings.qdrant_url)
    embedder = DeterministicEvalEmbeddingClient()
    vector_store = QdrantVectorStore(
        url=settings.qdrant_url,
        collection_name=collection_name,
        dimensions=embedder.dimensions,
        client=qdrant_client,
    )
    storage = LocalStorageBackend(root=tmp_path / "isolation_storage")

    def _override_db():
        with db_session_factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_storage_backend] = lambda: storage
    app.dependency_overrides[get_embedding_client] = lambda: embedder
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_llm_client] = _IsolationStubLLM
    app.dependency_overrides[get_rate_limiter] = lambda: InMemoryRateLimiter()
    app.dependency_overrides[get_reranker] = lambda: FlashRankReranker(
        model_name="ms-marco-MiniLM-L-12-v2",
        cache_dir="/tmp/flashrank",
    )

    alice_email = f"alice-{uuid.uuid4().hex}@acme.test"
    bob_email = f"bob-{uuid.uuid4().hex}@beta.test"
    created_org_ids: list[uuid.UUID] = []

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            assert (
                await client.post(
                    "/auth/register",
                    json={"email": alice_email, "password": "StrongPassword123!"},
                )
            ).status_code == 201
            assert (
                await client.post(
                    "/auth/register",
                    json={"email": bob_email, "password": "StrongPassword123!"},
                )
            ).status_code == 201

            alice_login_1 = (
                await client.post(
                    "/auth/login",
                    json={"email": alice_email, "password": "StrongPassword123!"},
                )
            ).json()["access_token"]
            alice_h1 = {"Authorization": f"Bearer {alice_login_1}"}

            org_a = (
                await client.post(
                    "/organizations",
                    json={
                        "name": "Alice Org",
                        "slug": f"alice-{uuid.uuid4().hex[:8]}",
                    },
                    headers=alice_h1,
                )
            ).json()
            org_a_id = org_a["id"]
            created_org_ids.append(uuid.UUID(org_a_id))

            doc_a = (
                await client.post(
                    "/documents",
                    json={"title": "Alice Policy", "visibility": "organization"},
                    headers={**alice_h1, "X-Organization-ID": org_a_id},
                )
            ).json()
            doc_a_id = doc_a["id"]

            upload_res = await client.post(
                f"/documents/{doc_a_id}/versions?async_ingest=false",
                files={
                    "file": (
                        "alice_leave.txt",
                        b"Acme grants 25 annual leave days to employees.",
                        "text/plain",
                    )
                },
                headers={**alice_h1, "X-Organization-ID": org_a_id},
            )
            assert upload_res.status_code == 201
            v1_id = upload_res.json()["version"]["id"]
            pub_res = await client.post(
                f"/documents/versions/{v1_id}/publish",
                headers={**alice_h1, "X-Organization-ID": org_a_id},
            )
            assert pub_res.status_code == 200

            # Simulate logging out and signing back in with a fresh JWT later.
            alice_login_2 = (
                await client.post(
                    "/auth/login",
                    json={"email": alice_email, "password": "StrongPassword123!"},
                )
            ).json()["access_token"]
            alice_h2 = {"Authorization": f"Bearer {alice_login_2}"}

            alice_orgs = (await client.get("/organizations", headers=alice_h2)).json()
            assert [o["id"] for o in alice_orgs] == [org_a_id]

            alice_docs = (
                await client.get(
                    "/documents",
                    headers={**alice_h2, "X-Organization-ID": org_a_id},
                )
            ).json()
            assert [d["id"] for d in alice_docs] == [doc_a_id]

            # Account B creates its own organization and tries reading Account A's org & doc.
            bob_token = (
                await client.post(
                    "/auth/login",
                    json={"email": bob_email, "password": "StrongPassword123!"},
                )
            ).json()["access_token"]
            bob_h = {"Authorization": f"Bearer {bob_token}"}

            org_b_id = (
                await client.post(
                    "/organizations",
                    json={
                        "name": "Bob Org",
                        "slug": f"bob-{uuid.uuid4().hex[:8]}",
                    },
                    headers=bob_h,
                )
            ).json()["id"]
            created_org_ids.append(uuid.UUID(org_b_id))

            bob_orgs = (await client.get("/organizations", headers=bob_h)).json()
            assert [o["id"] for o in bob_orgs] == [org_b_id]

            bob_docs_in_own_org = (
                await client.get(
                    "/documents",
                    headers={**bob_h, "X-Organization-ID": org_b_id},
                )
            ).json()
            assert bob_docs_in_own_org == []

            # Cross-tenant attempts against Org A are blocked cleanly with 403.
            assert (
                await client.get(
                    "/documents",
                    headers={**bob_h, "X-Organization-ID": org_a_id},
                )
            ).status_code == 403
            assert (
                await client.post(
                    "/search",
                    json={"query": "annual leave"},
                    headers={**bob_h, "X-Organization-ID": org_a_id},
                )
            ).status_code == 403
            assert (
                await client.post(
                    "/ask",
                    json={"question": "How many annual leave days?"},
                    headers={**bob_h, "X-Organization-ID": org_a_id},
                )
            ).status_code == 403
            # Querying Alice's document ID from inside Bob's org is denied cleanly (403).
            assert (
                await client.get(
                    f"/documents/{doc_a_id}",
                    headers={**bob_h, "X-Organization-ID": org_b_id},
                )
            ).status_code == 403
    finally:
        app.dependency_overrides.clear()
        if qdrant_client.collection_exists(collection_name):
            qdrant_client.delete_collection(collection_name)
        with db_session_factory() as session, session.begin():
            user_ids = list(
                session.scalars(
                    select(User.id).where(User.email.in_([alice_email, bob_email]))
                ).all()
            )
            doc_ids = list(
                session.scalars(
                    select(Document.id).where(
                        Document.organization_id.in_(created_org_ids)
                    )
                ).all()
            )
            version_ids = (
                list(
                    session.scalars(
                        select(DocumentVersion.id).where(
                            DocumentVersion.document_id.in_(doc_ids)
                        )
                    ).all()
                )
                if doc_ids
                else []
            )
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
            if doc_ids:
                session.execute(
                    delete(DocumentPermission).where(
                        DocumentPermission.document_id.in_(doc_ids)
                    )
                )
                session.execute(delete(Document).where(Document.id.in_(doc_ids)))
            session.execute(
                delete(AuditLog).where(
                    (AuditLog.organization_id.in_(created_org_ids))
                    | (AuditLog.actor_user_id.in_(user_ids))
                )
            )
            session.execute(
                delete(OrganizationMembership).where(
                    OrganizationMembership.organization_id.in_(created_org_ids)
                )
            )
            session.execute(
                delete(Organization).where(Organization.id.in_(created_org_ids))
            )
            if user_ids:
                session.execute(delete(User).where(User.id.in_(user_ids)))
