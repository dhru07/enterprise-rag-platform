import uuid
from typing import Annotated

import httpx
import pytest
import redis
from fastapi import Depends, FastAPI
from sqlalchemy import delete, select

from app.api.dependencies import (
    enforce_rate_limit,
    get_db_session,
    get_rate_limiter,
    require_org_membership,
    require_platform_admin,
)
from app.auth import (
    KNOWLEDGE_MANAGEMENT_ROLES,
    DocumentAccessDeniedError,
    DuplicateEmailError,
    InactiveUserError,
    InsufficientRoleError,
    InvalidCredentialsError,
    InvalidPasswordError,
    RedisRateLimiter,
    TenantAccessDeniedError,
    authenticate_user,
    build_rate_limit_key,
    can_access_document,
    grant_document_permission,
    refresh_user_tokens,
    register_user,
    require_org_role,
    resolve_allowed_document_ids,
    revoke_document_permission,
)
from app.core.config import get_settings
from app.database.models.audit_log import AuditLog
from app.database.models.document import Document
from app.database.models.document_permission import DocumentPermission
from app.database.models.membership import OrganizationMembership
from app.database.models.organization import Organization
from app.database.models.user import User


@pytest.fixture
def security_sandbox(db_session_factory):
    """Provision two isolated orgs and users with different RBAC roles."""
    org_a_id = uuid.uuid4()
    org_b_id = uuid.uuid4()

    with db_session_factory() as session:
        admin_a = register_user(
            session,
            email=f"admin-a-{uuid.uuid4().hex}@example.com",
            password="AdminPassword!123",
        )
        km_a = register_user(
            session,
            email=f"km-a-{uuid.uuid4().hex}@example.com",
            password="ManagerPassword!123",
        )
        emp_a = register_user(
            session,
            email=f"emp-a-{uuid.uuid4().hex}@example.com",
            password="EmployeePassword!123",
        )
        emp_b = register_user(
            session,
            email=f"emp-b-{uuid.uuid4().hex}@example.com",
            password="BetaPassword!123",
        )
        platform_admin = register_user(
            session,
            email=f"plat-{uuid.uuid4().hex}@example.com",
            password="PlatformPassword!123",
            is_platform_admin=True,
        )

        org_a = Organization(
            id=org_a_id,
            name="Security Org A",
            slug=f"sec-org-a-{uuid.uuid4().hex}",
            status="active",
        )
        org_b = Organization(
            id=org_b_id,
            name="Security Org B",
            slug=f"sec-org-b-{uuid.uuid4().hex}",
            status="active",
        )
        session.add_all([org_a, org_b])
        session.flush()

        session.add_all([
            OrganizationMembership(
                organization_id=org_a_id,
                user_id=admin_a.id,
                role="admin",
                status="active",
            ),
            OrganizationMembership(
                organization_id=org_a_id,
                user_id=km_a.id,
                role="knowledge_manager",
                status="active",
            ),
            OrganizationMembership(
                organization_id=org_a_id,
                user_id=emp_a.id,
                role="employee",
                status="active",
            ),
            OrganizationMembership(
                organization_id=org_b_id,
                user_id=emp_b.id,
                role="admin",
                status="active",
            ),
        ])

        doc_public_a = Document(
            organization_id=org_a_id,
            title="Org A Public Handbook",
            status="active",
            visibility="organization",
            created_by=admin_a.id,
        )
        doc_restricted_a = Document(
            organization_id=org_a_id,
            title="Org A Restricted Board Memo",
            status="active",
            visibility="restricted",
            created_by=admin_a.id,
        )
        doc_b = Document(
            organization_id=org_b_id,
            title="Org B Confidential Plan",
            status="active",
            visibility="organization",
            created_by=emp_b.id,
        )
        session.add_all([doc_public_a, doc_restricted_a, doc_b])
        session.commit()

    user_ids = [admin_a.id, km_a.id, emp_a.id, emp_b.id, platform_admin.id]
    org_ids = [org_a_id, org_b_id]
    doc_ids = [doc_public_a.id, doc_restricted_a.id, doc_b.id]

    yield {
        "org_a_id": org_a_id,
        "org_b_id": org_b_id,
        "admin_a": admin_a,
        "km_a": km_a,
        "emp_a": emp_a,
        "emp_b": emp_b,
        "platform_admin": platform_admin,
        "doc_public_a": doc_public_a,
        "doc_restricted_a": doc_restricted_a,
        "doc_b": doc_b,
    }

    with db_session_factory() as session:
        session.execute(
            delete(DocumentPermission).where(
                DocumentPermission.document_id.in_(doc_ids)
            )
        )
        session.execute(
            delete(AuditLog).where(
                (AuditLog.organization_id.in_(org_ids))
                | (AuditLog.actor_user_id.in_(user_ids))
            )
        )
        session.execute(delete(Document).where(Document.id.in_(doc_ids)))
        session.execute(
            delete(OrganizationMembership).where(
                OrganizationMembership.organization_id.in_(org_ids)
            )
        )
        session.execute(delete(User).where(User.id.in_(user_ids)))
        session.execute(delete(Organization).where(Organization.id.in_(org_ids)))
        session.commit()


def test_registration_login_refresh_and_audit_logs(db_session, security_sandbox):
    emp_a = security_sandbox["emp_a"]

    with pytest.raises(InvalidPasswordError):
        register_user(db_session, email="weak@example.com", password="short")

    with pytest.raises(DuplicateEmailError):
        register_user(
            db_session,
            email=emp_a.email.upper(),
            password="ValidPassword!99",
        )

    # Failed login records an audit event with outcome='denied'.
    with pytest.raises(InvalidCredentialsError):
        authenticate_user(
            db_session,
            email=emp_a.email,
            password="WrongPassword!123",
            ip_address="127.0.0.1",
        )

    denied_log = db_session.scalar(
        select(AuditLog).where(
            AuditLog.actor_user_id == emp_a.id,
            AuditLog.action == "auth.login_failed",
        )
    )
    assert denied_log is not None
    assert denied_log.outcome == "denied"
    assert denied_log.ip_address == "127.0.0.1"
    db_session.commit()

    # Successful login + refresh rotation.
    tokens = authenticate_user(
        db_session,
        email=emp_a.email,
        password="EmployeePassword!123",
    )
    assert tokens.user_id == emp_a.id

    rotated = refresh_user_tokens(db_session, refresh_token=tokens.refresh_token)
    assert rotated.user_id == emp_a.id

    # Deactivating the user blocks login and refresh immediately.
    user_row = db_session.get(User, emp_a.id)
    assert user_row is not None
    user_row.is_active = False
    db_session.commit()

    with pytest.raises(InactiveUserError):
        authenticate_user(
            db_session,
            email=emp_a.email,
            password="EmployeePassword!123",
        )
    with pytest.raises(InactiveUserError):
        refresh_user_tokens(db_session, refresh_token=rotated.refresh_token)


def test_rbac_and_document_acl_grant_revoke_and_cross_tenant_rejection(
    db_session, security_sandbox
):
    org_a_id = security_sandbox["org_a_id"]
    admin_a = security_sandbox["admin_a"]
    emp_a = security_sandbox["emp_a"]
    emp_b = security_sandbox["emp_b"]
    doc_public_a = security_sandbox["doc_public_a"]
    doc_restricted_a = security_sandbox["doc_restricted_a"]
    doc_b = security_sandbox["doc_b"]

    # Employee cannot perform knowledge management operations.
    with pytest.raises(InsufficientRoleError):
        require_org_role(
            db_session,
            user_id=emp_a.id,
            organization_id=org_a_id,
            allowed_roles=KNOWLEDGE_MANAGEMENT_ROLES,
        )

    # Org B user cannot access Org A.
    with pytest.raises(TenantAccessDeniedError):
        resolve_allowed_document_ids(
            db_session,
            user_id=emp_b.id,
            organization_id=org_a_id,
        )

    # Admin sees all Org A docs; Employee sees only org-wide docs initially.
    admin_docs = set(
        resolve_allowed_document_ids(
            db_session, user_id=admin_a.id, organization_id=org_a_id
        )
    )
    assert admin_docs == {doc_public_a.id, doc_restricted_a.id}

    emp_docs = set(
        resolve_allowed_document_ids(
            db_session, user_id=emp_a.id, organization_id=org_a_id
        )
    )
    assert emp_docs == {doc_public_a.id}
    assert (
        can_access_document(
            db_session,
            user_id=emp_a.id,
            organization_id=org_a_id,
            document_id=doc_restricted_a.id,
        )
        is False
    )

    # Cross-tenant permission grant must be rejected.
    with pytest.raises(TenantAccessDeniedError):
        grant_document_permission(
            db_session,
            organization_id=org_a_id,
            document_id=doc_restricted_a.id,
            granted_by=admin_a.id,
            user_id=emp_b.id,
        )
    with pytest.raises(DocumentAccessDeniedError):
        grant_document_permission(
            db_session,
            organization_id=org_a_id,
            document_id=doc_b.id,
            granted_by=admin_a.id,
            user_id=emp_a.id,
        )

    # Grant explicit read permission to emp_a -> immediate access.
    grant_document_permission(
        db_session,
        organization_id=org_a_id,
        document_id=doc_restricted_a.id,
        granted_by=admin_a.id,
        user_id=emp_a.id,
        permission="read",
    )
    assert (
        can_access_document(
            db_session,
            user_id=emp_a.id,
            organization_id=org_a_id,
            document_id=doc_restricted_a.id,
        )
        is True
    )

    # Revoke permission -> immediate denial + audit log recorded.
    assert (
        revoke_document_permission(
            db_session,
            organization_id=org_a_id,
            document_id=doc_restricted_a.id,
            revoked_by=admin_a.id,
            user_id=emp_a.id,
        )
        is True
    )
    assert (
        can_access_document(
            db_session,
            user_id=emp_a.id,
            organization_id=org_a_id,
            document_id=doc_restricted_a.id,
        )
        is False
    )


@pytest.mark.asyncio
async def test_fastapi_auth_dependencies_and_redis_rate_limiting(
    db_session_factory, security_sandbox
):
    settings = get_settings()
    redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=False)
    limiter = RedisRateLimiter(redis_client)

    app = FastAPI()

    def _override_db():
        with db_session_factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_rate_limiter] = lambda: limiter

    org_manage_dep = require_org_membership(KNOWLEDGE_MANAGEMENT_ROLES)
    rate_limit_dep = enforce_rate_limit(
        scope="test_manage",
        limit=2,
        window_seconds=60,
    )

    @app.get("/org-manage")
    def org_manage(
        membership: Annotated[object, Depends(org_manage_dep)],
        _: Annotated[None, Depends(rate_limit_dep)],
    ):
        return {"role": membership.role}

    @app.get("/platform-health")
    def platform_health(
        user: Annotated[User, Depends(require_platform_admin)],
    ):
        return {"admin_id": str(user.id)}

    with db_session_factory() as session:
        emp_tokens = authenticate_user(
            session,
            email=security_sandbox["emp_a"].email,
            password="EmployeePassword!123",
        )
        km_tokens = authenticate_user(
            session,
            email=security_sandbox["km_a"].email,
            password="ManagerPassword!123",
        )
        plat_tokens = authenticate_user(
            session,
            email=security_sandbox["platform_admin"].email,
            password="PlatformPassword!123",
        )

    org_a_id = security_sandbox["org_a_id"]
    org_b_id = security_sandbox["org_b_id"]

    # Clear test Redis rate-limit key before and after test.
    km_key = build_rate_limit_key(
        scope="test_manage",
        organization_id=org_a_id,
        user_id=security_sandbox["km_a"].id,
    )
    emp_key = build_rate_limit_key(
        scope="test_manage",
        organization_id=org_a_id,
        user_id=security_sandbox["emp_a"].id,
    )
    redis_client.delete(km_key, emp_key)

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            # Missing bearer token -> 401.
            unauth = await client.get(
                "/org-manage",
                headers={"X-Organization-ID": str(org_a_id)},
            )
            assert unauth.status_code == 401

            # Employee blocked from knowledge management route -> 403.
            emp_denied = await client.get(
                "/org-manage",
                headers={
                    "Authorization": f"Bearer {emp_tokens.access_token}",
                    "X-Organization-ID": str(org_a_id),
                },
            )
            assert emp_denied.status_code == 403

            # Cross-tenant access blocked -> 403 + audit event.
            cross_tenant = await client.get(
                "/org-manage",
                headers={
                    "Authorization": f"Bearer {km_tokens.access_token}",
                    "X-Organization-ID": str(org_b_id),
                },
            )
            assert cross_tenant.status_code == 403

            # Knowledge manager allowed twice, 3rd request hits Redis 429.
            ok1 = await client.get(
                "/org-manage",
                headers={
                    "Authorization": f"Bearer {km_tokens.access_token}",
                    "X-Organization-ID": str(org_a_id),
                },
            )
            ok2 = await client.get(
                "/org-manage",
                headers={
                    "Authorization": f"Bearer {km_tokens.access_token}",
                    "X-Organization-ID": str(org_a_id),
                },
            )
            throttled = await client.get(
                "/org-manage",
                headers={
                    "Authorization": f"Bearer {km_tokens.access_token}",
                    "X-Organization-ID": str(org_a_id),
                },
            )
            assert ok1.status_code == 200
            assert ok2.status_code == 200
            assert throttled.status_code == 429
            assert int(throttled.headers["Retry-After"]) >= 1

            # Platform admin dependency check.
            non_admin = await client.get(
                "/platform-health",
                headers={"Authorization": f"Bearer {emp_tokens.access_token}"},
            )
            admin_ok = await client.get(
                "/platform-health",
                headers={"Authorization": f"Bearer {plat_tokens.access_token}"},
            )
            assert non_admin.status_code == 403
            assert admin_ok.status_code == 200
    finally:
        redis_client.delete(km_key, emp_key)
        redis_client.close()
