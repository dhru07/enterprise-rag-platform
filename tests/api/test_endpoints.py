import uuid

import httpx
import pytest
from qdrant_client import QdrantClient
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
from app.ingestion.storage_backends.local import LocalStorageBackend
from app.ingestion.vector_store import QdrantVectorStore
from app.main import app
from app.retrieval import FlashRankReranker
from evaluation.benchmarks.runner import DeterministicEvalEmbeddingClient


class _ApiStubLLM:
    provider_name = "gemini"
    model_name = "gemini-2.5-flash"

    def generate(self, *, system_prompt, messages, **kwargs):
        last_msg = messages[-1]["content"]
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


@pytest.fixture
def api_test_env(db_session_factory, tmp_path):
    """Override FastAPI runtime dependencies with isolated test Postgres & Qdrant."""
    settings = get_settings()
    collection_name = f"test_api_{uuid.uuid4().hex}"
    qdrant_client = QdrantClient(url=settings.qdrant_url)
    embedder = DeterministicEvalEmbeddingClient()
    vector_store = QdrantVectorStore(
        url=settings.qdrant_url,
        collection_name=collection_name,
        dimensions=embedder.dimensions,
        client=qdrant_client,
    )
    storage = LocalStorageBackend(root=tmp_path / "api_storage")
    limiter = InMemoryRateLimiter()
    llm = _ApiStubLLM()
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
    app.dependency_overrides[get_rate_limiter] = lambda: limiter

    created_user_emails: list[str] = []
    created_org_slugs: list[str] = []

    yield {
        "register_email": created_user_emails.append,
        "register_slug": created_org_slugs.append,
        "db_session_factory": db_session_factory,
    }

    app.dependency_overrides.clear()

    if qdrant_client.collection_exists(collection_name):
        qdrant_client.delete_collection(collection_name)

    with db_session_factory() as session:
        user_ids = (
            list(
                session.scalars(
                    select(User.id).where(User.email.in_(created_user_emails))
                ).all()
            )
            if created_user_emails
            else []
        )
        org_ids = (
            list(
                session.scalars(
                    select(Organization.id).where(
                        Organization.slug.in_(created_org_slugs)
                    )
                ).all()
            )
            if created_org_slugs
            else []
        )
        doc_ids = (
            list(
                session.scalars(
                    select(Document.id).where(Document.organization_id.in_(org_ids))
                ).all()
            )
            if org_ids
            else []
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
        if doc_ids:
            session.execute(
                delete(DocumentPermission).where(
                    DocumentPermission.document_id.in_(doc_ids)
                )
            )
            session.execute(
                delete(DocumentVersion).where(
                    DocumentVersion.document_id.in_(doc_ids)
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
        session.commit()


@pytest.mark.asyncio
async def test_full_api_workflow_auth_upload_publish_acl_search_ask_admin(
    api_test_env,
):
    owner_email = f"owner-{uuid.uuid4().hex}@example.com"
    emp_email = f"emp-{uuid.uuid4().hex}@example.com"
    plat_email = f"plat-{uuid.uuid4().hex}@example.com"
    org_slug = f"acme-api-{uuid.uuid4().hex[:8]}"

    api_test_env["register_email"](owner_email)
    api_test_env["register_email"](emp_email)
    api_test_env["register_email"](plat_email)
    api_test_env["register_slug"](org_slug)

    # Seed platform admin directly in DB.
    with api_test_env["db_session_factory"]() as session:
        register_user(
            session,
            email=plat_email,
            password="PlatformPassword!123",
            is_platform_admin=True,
        )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        # 1. Register owner & employee.
        r_owner = await client.post(
            "/auth/register",
            json={"email": owner_email, "password": "OwnerPassword!123"},
        )
        assert r_owner.status_code == 201

        r_dup = await client.post(
            "/auth/register",
            json={"email": owner_email, "password": "OwnerPassword!123"},
        )
        assert r_dup.status_code == 409

        r_emp = await client.post(
            "/auth/register",
            json={"email": emp_email, "password": "EmpPassword!123"},
        )
        assert r_emp.status_code == 201
        emp_id = r_emp.json()["id"]

        # 2. Login + /auth/me + /auth/refresh.
        login_owner = await client.post(
            "/auth/login",
            json={"email": owner_email, "password": "OwnerPassword!123"},
        )
        assert login_owner.status_code == 200
        owner_token = login_owner.json()["access_token"]
        owner_refresh = login_owner.json()["refresh_token"]

        me_resp = await client.get(
            "/auth/me",
            headers={"Authorization": f"Bearer {owner_token}"},
        )
        assert me_resp.status_code == 200
        assert me_resp.json()["email"] == owner_email

        refreshed = await client.post(
            "/auth/refresh",
            json={"refresh_token": owner_refresh},
        )
        assert refreshed.status_code == 200
        owner_token = refreshed.json()["access_token"]

        login_emp = await client.post(
            "/auth/login",
            json={"email": emp_email, "password": "EmpPassword!123"},
        )
        emp_token = login_emp.json()["access_token"]

        login_plat = await client.post(
            "/auth/login",
            json={"email": plat_email, "password": "PlatformPassword!123"},
        )
        plat_token = login_plat.json()["access_token"]

        # 3. Create organization & add employee membership.
        org_resp = await client.post(
            "/organizations",
            json={"name": "Acme API Org", "slug": org_slug},
            headers={"Authorization": f"Bearer {owner_token}"},
        )
        assert org_resp.status_code == 201
        org_id = org_resp.json()["id"]

        add_emp = await client.post(
            f"/organizations/{org_id}/memberships",
            json={"email": emp_email, "role": "employee", "status": "active"},
            headers={"Authorization": f"Bearer {owner_token}"},
        )
        assert add_emp.status_code == 200
        assert add_emp.json()["role"] == "employee"

        # 4. Create org-wide doc & restricted doc (employee blocked from creating).
        emp_create_denied = await client.post(
            "/documents",
            json={"title": "Denied", "visibility": "organization"},
            headers={
                "Authorization": f"Bearer {emp_token}",
                "X-Organization-ID": org_id,
            },
        )
        assert emp_create_denied.status_code == 403

        doc_public_resp = await client.post(
            "/documents",
            json={"title": "Annual Leave Policy", "visibility": "organization"},
            headers={
                "Authorization": f"Bearer {owner_token}",
                "X-Organization-ID": org_id,
            },
        )
        assert doc_public_resp.status_code == 201
        doc_public_id = doc_public_resp.json()["id"]

        doc_restricted_resp = await client.post(
            "/documents",
            json={"title": "Board Secret Plan", "visibility": "restricted"},
            headers={
                "Authorization": f"Bearer {owner_token}",
                "X-Organization-ID": org_id,
            },
        )
        assert doc_restricted_resp.status_code == 201
        doc_restricted_id = doc_restricted_resp.json()["id"]

        # 5. Upload version (multipart), check job, and publish.
        upload_resp = await client.post(
            f"/documents/{doc_public_id}/versions",
            files={
                "file": (
                    "leave.txt",
                    b"## Leave Policy\n\nFull-time staff receive 25 annual leave days.",
                    "text/plain",
                )
            },
            headers={
                "Authorization": f"Bearer {owner_token}",
                "X-Organization-ID": org_id,
            },
        )
        assert upload_resp.status_code == 201
        version_id = upload_resp.json()["version"]["id"]
        job_id = upload_resp.json()["job"]["id"]
        assert upload_resp.json()["version"]["processing_status"] == "completed"
        assert upload_resp.json()["job"]["status"] == "completed"

        job_resp = await client.get(
            f"/documents/jobs/{job_id}",
            headers={
                "Authorization": f"Bearer {emp_token}",
                "X-Organization-ID": org_id,
            },
        )
        assert job_resp.status_code == 200
        assert job_resp.json()["status"] == "completed"

        # Before publishing, search finds 0 hits.
        pre_pub_search = await client.post(
            "/search",
            json={"query": "annual leave days", "top_k": 5},
            headers={
                "Authorization": f"Bearer {emp_token}",
                "X-Organization-ID": org_id,
            },
        )
        assert pre_pub_search.status_code == 200
        assert pre_pub_search.json()["total_hits"] == 0

        # Publish version -> Qdrant updated -> search and /ask succeed.
        pub_resp = await client.post(
            f"/documents/versions/{version_id}/publish",
            headers={
                "Authorization": f"Bearer {owner_token}",
                "X-Organization-ID": org_id,
            },
        )
        assert pub_resp.status_code == 200
        assert pub_resp.json()["publication_status"] == "published"

        search_resp = await client.post(
            "/search",
            json={"query": "annual leave days", "top_k": 5},
            headers={
                "Authorization": f"Bearer {emp_token}",
                "X-Organization-ID": org_id,
            },
        )
        assert search_resp.status_code == 200
        assert search_resp.json()["total_hits"] == 1
        assert search_resp.json()["hits"][0]["document_id"] == doc_public_id

        ask_resp = await client.post(
            "/ask",
            json={"question": "How many annual leave days do staff receive?"},
            headers={
                "Authorization": f"Bearer {emp_token}",
                "X-Organization-ID": org_id,
            },
        )
        assert ask_resp.status_code == 200
        assert ask_resp.json()["answered"] is True
        assert ask_resp.json()["status"] == "answered"
        assert ask_resp.json()["citations"][0]["document_id"] == doc_public_id

        # 6. Restricted doc ACL grant & revoke via API.
        restricted_denied = await client.get(
            f"/documents/{doc_restricted_id}",
            headers={
                "Authorization": f"Bearer {emp_token}",
                "X-Organization-ID": org_id,
            },
        )
        assert restricted_denied.status_code == 403

        grant_resp = await client.post(
            f"/documents/{doc_restricted_id}/permissions",
            json={"user_id": emp_id, "permission": "read"},
            headers={
                "Authorization": f"Bearer {owner_token}",
                "X-Organization-ID": org_id,
            },
        )
        assert grant_resp.status_code == 201

        restricted_allowed = await client.get(
            f"/documents/{doc_restricted_id}",
            headers={
                "Authorization": f"Bearer {emp_token}",
                "X-Organization-ID": org_id,
            },
        )
        assert restricted_allowed.status_code == 200

        revoke_resp = await client.delete(
            f"/documents/{doc_restricted_id}/permissions",
            params={"user_id": emp_id},
            headers={
                "Authorization": f"Bearer {owner_token}",
                "X-Organization-ID": org_id,
            },
        )
        assert revoke_resp.status_code == 200
        assert revoke_resp.json()["revoked"] is True

        # 7. Withdraw version -> excluded from search immediately.
        withdraw_resp = await client.post(
            f"/documents/versions/{version_id}/withdraw",
            headers={
                "Authorization": f"Bearer {owner_token}",
                "X-Organization-ID": org_id,
            },
        )
        assert withdraw_resp.status_code == 200
        assert withdraw_resp.json()["publication_status"] == "withdrawn"

        post_withdraw_search = await client.post(
            "/search",
            json={"query": "annual leave days", "top_k": 5},
            headers={
                "Authorization": f"Bearer {emp_token}",
                "X-Organization-ID": org_id,
            },
        )
        assert post_withdraw_search.status_code == 200
        assert post_withdraw_search.json()["total_hits"] == 0

        # 8. Platform Admin endpoints.
        emp_admin_denied = await client.get(
            "/admin/stats",
            headers={"Authorization": f"Bearer {emp_token}"},
        )
        assert emp_admin_denied.status_code == 403

        jobs_resp = await client.get(
            "/admin/jobs",
            headers={"Authorization": f"Bearer {plat_token}"},
        )
        assert jobs_resp.status_code == 200
        assert any(j["id"] == job_id for j in jobs_resp.json())

        audit_resp = await client.get(
            "/admin/audit-logs",
            params={"organization_id": org_id},
            headers={"Authorization": f"Bearer {plat_token}"},
        )
        assert audit_resp.status_code == 200
        actions = {log["action"] for log in audit_resp.json()}
        assert "document.created" in actions
        assert "qa.ask" in actions

        stats_resp = await client.get(
            "/admin/stats",
            headers={"Authorization": f"Bearer {plat_token}"},
        )
        assert stats_resp.status_code == 200
        assert stats_resp.json()["organizations_count"] >= 1
