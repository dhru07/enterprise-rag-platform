import uuid
from collections.abc import Collection
from typing import Literal

from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from app.auth.audit import record_audit_event
from app.database.models.document import Document
from app.database.models.document_permission import DocumentPermission
from app.database.models.membership import OrganizationMembership
from app.database.models.organization import Organization
from app.database.models.user import User

OrgRole = Literal["owner", "admin", "knowledge_manager", "employee"]
PermissionLevel = Literal["read", "write"]

ORG_ADMIN_ROLES: frozenset[str] = frozenset({"owner", "admin"})
KNOWLEDGE_MANAGEMENT_ROLES: frozenset[str] = frozenset({
    "owner",
    "admin",
    "knowledge_manager",
})
ALL_ORG_ROLES: frozenset[str] = frozenset({
    "owner",
    "admin",
    "knowledge_manager",
    "employee",
})


class AuthorizationError(Exception):
    """Base exception for tenant and RBAC authorization failures."""


class TenantAccessDeniedError(AuthorizationError):
    """Raised when a user lacks active membership in an active organization."""


class InsufficientRoleError(AuthorizationError):
    """Raised when a user's organizational role lacks required privileges."""


class DocumentAccessDeniedError(AuthorizationError):
    """Raised when a user cannot access or manage a document."""


def resolve_org_membership(
    session: Session,
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
) -> OrganizationMembership:
    """Verify active user, active organization, and active membership."""
    stmt = (
        select(OrganizationMembership)
        .join(User, OrganizationMembership.user_id == User.id)
        .join(
            Organization,
            OrganizationMembership.organization_id == Organization.id,
        )
        .where(
            OrganizationMembership.user_id == user_id,
            OrganizationMembership.organization_id == organization_id,
            OrganizationMembership.status == "active",
            User.is_active.is_(True),
            Organization.status == "active",
        )
    )

    if session.in_transaction():
        membership = session.scalar(stmt)
    else:
        with session.begin():
            membership = session.scalar(stmt)

    if membership is None:
        raise TenantAccessDeniedError(
            f"User {user_id} does not have active access to organization "
            f"{organization_id}."
        )
    return membership


def require_org_role(
    session: Session,
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    allowed_roles: Collection[str],
) -> OrganizationMembership:
    """Verify active tenant membership and that role is in allowed_roles."""
    def _verify() -> OrganizationMembership:
        membership = resolve_org_membership(
            session,
            user_id=user_id,
            organization_id=organization_id,
        )
        if membership.role not in allowed_roles:
            raise InsufficientRoleError(
                f"Role '{membership.role}' is not permitted for this operation."
            )
        return membership

    if session.in_transaction():
        return _verify()
    with session.begin():
        membership = _verify()
        session.expunge(membership)
        return membership


def grant_document_permission(
    session: Session,
    *,
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    granted_by: uuid.UUID,
    user_id: uuid.UUID | None = None,
    role: OrgRole | None = None,
    permission: PermissionLevel = "read",
) -> DocumentPermission:
    """Grant user- or role-based access to a document within the same tenant."""
    if (user_id is None) == (role is None):
        raise ValueError("Specify exactly one of user_id or role.")
    if role is not None and role not in ALL_ORG_ROLES:
        raise ValueError(f"Unsupported role: {role}")
    if permission not in {"read", "write"}:
        raise ValueError(f"Unsupported permission level: {permission}")

    require_org_role(
        session,
        user_id=granted_by,
        organization_id=organization_id,
        allowed_roles=KNOWLEDGE_MANAGEMENT_ROLES,
    )

    def _apply() -> DocumentPermission:
        document = session.scalar(
            select(Document).where(
                Document.id == document_id,
                Document.organization_id == organization_id,
                Document.status == "active",
            )
        )
        if document is None:
            raise DocumentAccessDeniedError(
                f"Active document {document_id} does not exist in organization."
            )

        if user_id is not None:
            target_member = session.scalar(
                select(OrganizationMembership.id).where(
                    OrganizationMembership.organization_id == organization_id,
                    OrganizationMembership.user_id == user_id,
                    OrganizationMembership.status == "active",
                )
            )
            if target_member is None:
                raise TenantAccessDeniedError(
                    f"Target user {user_id} is not an active member of "
                    f"organization {organization_id}."
                )

        existing_stmt = select(DocumentPermission).where(
            DocumentPermission.document_id == document_id
        )
        if user_id is not None:
            existing_stmt = existing_stmt.where(
                DocumentPermission.user_id == user_id
            )
        else:
            existing_stmt = existing_stmt.where(DocumentPermission.role == role)

        grant = session.scalar(existing_stmt)
        if grant is None:
            grant = DocumentPermission(
                document_id=document_id,
                user_id=user_id,
                role=role,
                permission=permission,
                granted_by=granted_by,
            )
            session.add(grant)
        else:
            grant.permission = permission
            grant.granted_by = granted_by

        session.flush()
        record_audit_event(
            session,
            action="document.permission_granted",
            outcome="success",
            organization_id=organization_id,
            actor_user_id=granted_by,
            resource_type="document",
            resource_id=document_id,
            details={
                "target_user_id": str(user_id) if user_id else None,
                "target_role": role,
                "permission": permission,
            },
        )
        return grant

    if session.in_transaction():
        return _apply()
    with session.begin():
        return _apply()


def revoke_document_permission(
    session: Session,
    *,
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    revoked_by: uuid.UUID,
    user_id: uuid.UUID | None = None,
    role: OrgRole | None = None,
) -> bool:
    """Revoke a user- or role-based permission grant on a tenant document."""
    if (user_id is None) == (role is None):
        raise ValueError("Specify exactly one of user_id or role.")

    require_org_role(
        session,
        user_id=revoked_by,
        organization_id=organization_id,
        allowed_roles=KNOWLEDGE_MANAGEMENT_ROLES,
    )

    def _apply() -> bool:
        document = session.scalar(
            select(Document.id).where(
                Document.id == document_id,
                Document.organization_id == organization_id,
            )
        )
        if document is None:
            raise DocumentAccessDeniedError(
                f"Document {document_id} does not exist in organization."
            )

        stmt = delete(DocumentPermission).where(
            DocumentPermission.document_id == document_id
        )
        if user_id is not None:
            stmt = stmt.where(DocumentPermission.user_id == user_id)
        else:
            stmt = stmt.where(DocumentPermission.role == role)

        res = session.execute(stmt)
        deleted = (res.rowcount or 0) > 0
        record_audit_event(
            session,
            action="document.permission_revoked",
            outcome="success",
            organization_id=organization_id,
            actor_user_id=revoked_by,
            resource_type="document",
            resource_id=document_id,
            details={
                "target_user_id": str(user_id) if user_id else None,
                "target_role": role,
                "deleted": deleted,
            },
        )
        return deleted

    if session.in_transaction():
        return _apply()
    with session.begin():
        return _apply()


def resolve_allowed_document_ids(
    session: Session,
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
) -> list[uuid.UUID]:
    """Return active document IDs the user is authorized to retrieve in org."""
    def _query() -> list[uuid.UUID]:
        membership = resolve_org_membership(
            session,
            user_id=user_id,
            organization_id=organization_id,
        )
        if membership.role in ORG_ADMIN_ROLES:
            stmt = select(Document.id).where(
                Document.organization_id == organization_id,
                Document.status == "active",
            )
            return list(session.scalars(stmt).all())

        permitted_doc_ids = select(DocumentPermission.document_id).where(
            or_(
                DocumentPermission.user_id == user_id,
                DocumentPermission.role == membership.role,
            )
        )
        stmt = select(Document.id).where(
            Document.organization_id == organization_id,
            Document.status == "active",
            or_(
                Document.visibility == "organization",
                Document.id.in_(permitted_doc_ids),
            ),
        )
        return list(session.scalars(stmt).all())

    if session.in_transaction():
        return _query()
    with session.begin():
        return _query()


def can_access_document(
    session: Session,
    *,
    user_id: uuid.UUID,
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
) -> bool:
    """Check whether user has read access to a single active document in org."""
    allowed_ids = resolve_allowed_document_ids(
        session,
        user_id=user_id,
        organization_id=organization_id,
    )
    return document_id in set(allowed_ids)
