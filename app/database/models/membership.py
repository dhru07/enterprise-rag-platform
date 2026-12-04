import uuid
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, ForeignKey, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

if TYPE_CHECKING:
    from app.database.models.organization import Organization
    from app.database.models.user import User


class OrganizationMembership(Base):
    __tablename__ = "organization_memberships"

    __table_args__ = (
    UniqueConstraint(
        "organization_id",
        "user_id",
        name="uq_organization_user",
    ),
    CheckConstraint(
        "role IN ('owner', 'admin', 'knowledge_manager', 'employee')",
        name="ck_membership_role",
    ),
    CheckConstraint(
        "status IN ('active', 'invited', 'suspended')",
        name="ck_membership_status",
    ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(
        String(30), nullable=False, default="employee"
    )
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="active"
    )

    organization: Mapped["Organization"] = relationship(
        back_populates="memberships"
    )
    user: Mapped["User"] = relationship(back_populates="memberships")