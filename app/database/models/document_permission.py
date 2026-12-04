import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

if TYPE_CHECKING:
    from app.database.models.document import Document
    from app.database.models.user import User


class DocumentPermission(Base):
    """Explicit user- or role-based access grant on a restricted document."""

    __tablename__ = "document_permissions"
    __table_args__ = (
        CheckConstraint(
            "(user_id IS NOT NULL AND role IS NULL) OR "
            "(user_id IS NULL AND role IS NOT NULL)",
            name="ck_document_permission_principal",
        ),
        CheckConstraint(
            "role IS NULL OR role IN ('owner', 'admin', 'knowledge_manager', 'employee')",
            name="ck_document_permission_role",
        ),
        CheckConstraint(
            "permission IN ('read', 'write')",
            name="ck_document_permission_level",
        ),
        Index(
            "uq_document_permission_document_user",
            "document_id",
            "user_id",
            unique=True,
            postgresql_where=text("user_id IS NOT NULL"),
        ),
        Index(
            "uq_document_permission_document_role",
            "document_id",
            "role",
            unique=True,
            postgresql_where=text("role IS NOT NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    role: Mapped[str | None] = mapped_column(String(30), nullable=True)
    permission: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="read",
        server_default=text("'read'"),
    )
    granted_by: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    document: Mapped["Document"] = relationship(back_populates="permissions")
    user: Mapped["User | None"] = relationship(foreign_keys=[user_id])
    granter: Mapped["User"] = relationship(foreign_keys=[granted_by])
