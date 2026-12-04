import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.audit import record_audit_event
from app.auth.permissions import ORG_ADMIN_ROLES, OrgRole, require_org_role
from app.database.models.membership import OrganizationMembership
from app.database.models.organization import Organization
from app.database.models.user import User


class OrganizationError(Exception):
    """Base exception for organization and membership operations."""


class DuplicateOrganizationSlugError(OrganizationError):
    """Raised when an organization slug already exists."""


class TargetUserNotFoundError(OrganizationError):
    """Raised when adding membership for an unknown user email."""


def create_organization(
    session: Session,
    *,
    name: str,
    slug: str,
    owner_user_id: uuid.UUID,
) -> tuple[Organization, OrganizationMembership]:
    """Create an active organization and assign owner membership atomically."""
    normalized_slug = slug.strip().lower()

    def _create() -> tuple[Organization, OrganizationMembership]:
        existing = session.scalar(
            select(Organization.id).where(Organization.slug == normalized_slug)
        )
        if existing is not None:
            raise DuplicateOrganizationSlugError(
                f"Organization slug '{normalized_slug}' already exists."
            )

        org = Organization(
            name=name.strip(),
            slug=normalized_slug,
            status="active",
        )
        session.add(org)
        session.flush()

        membership = OrganizationMembership(
            organization_id=org.id,
            user_id=owner_user_id,
            role="owner",
            status="active",
        )
        session.add(membership)
        session.flush()

        record_audit_event(
            session,
            action="organization.created",
            outcome="success",
            organization_id=org.id,
            actor_user_id=owner_user_id,
            resource_type="organization",
            resource_id=org.id,
            details={"slug": normalized_slug},
        )
        return org, membership

    if session.in_transaction():
        return _create()
    with session.begin():
        return _create()


def list_user_organizations(
    session: Session,
    *,
    user_id: uuid.UUID,
) -> list[tuple[Organization, OrganizationMembership]]:
    """Return active organizations and memberships for user_id."""
    stmt = (
        select(Organization, OrganizationMembership)
        .join(
            OrganizationMembership,
            OrganizationMembership.organization_id == Organization.id,
        )
        .where(
            OrganizationMembership.user_id == user_id,
            OrganizationMembership.status == "active",
            Organization.status == "active",
        )
        .order_by(Organization.created_at)
    )
    if session.in_transaction():
        return list(session.execute(stmt).all())
    with session.begin():
        return list(session.execute(stmt).all())


def upsert_organization_membership(
    session: Session,
    *,
    organization_id: uuid.UUID,
    actor_user_id: uuid.UUID,
    target_email: str,
    role: OrgRole,
    status: str = "active",
) -> OrganizationMembership:
    """Invite or update a user's membership role/status in an organization."""
    require_org_role(
        session,
        user_id=actor_user_id,
        organization_id=organization_id,
        allowed_roles=ORG_ADMIN_ROLES,
    )
    normalized_email = target_email.strip().lower()

    def _upsert() -> OrganizationMembership:
        target_user = session.scalar(
            select(User).where(User.email == normalized_email)
        )
        if target_user is None:
            raise TargetUserNotFoundError(
                f"User '{normalized_email}' does not exist."
            )

        membership = session.scalar(
            select(OrganizationMembership).where(
                OrganizationMembership.organization_id == organization_id,
                OrganizationMembership.user_id == target_user.id,
            )
        )
        if membership is None:
            membership = OrganizationMembership(
                organization_id=organization_id,
                user_id=target_user.id,
                role=role,
                status=status,
            )
            session.add(membership)
        else:
            membership.role = role
            membership.status = status

        session.flush()
        record_audit_event(
            session,
            action="organization.membership_updated",
            outcome="success",
            organization_id=organization_id,
            actor_user_id=actor_user_id,
            resource_type="organization_membership",
            resource_id=membership.id,
            details={
                "target_user_id": str(target_user.id),
                "role": role,
                "status": status,
            },
        )
        return membership

    if session.in_transaction():
        return _upsert()
    with session.begin():
        return _upsert()
