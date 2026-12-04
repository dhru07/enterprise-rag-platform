import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

if TYPE_CHECKING:
    from app.database.models.document import Document
    from app.database.models.document_chunk import DocumentChunkRecord
    from app.database.models.document_extraction import DocumentExtraction
    from app.database.models.ingestion_job import IngestionJob
    from app.database.models.user import User


class DocumentVersion(Base):
    __tablename__ = "document_versions"

    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "version_number",
            name="uq_document_version_number",
        ),
        CheckConstraint(
            "version_number > 0",
            name="ck_document_version_positive",
        ),
        CheckConstraint(
            "file_size_bytes > 0",
            name="ck_document_version_file_size",
        ),
        CheckConstraint(
            "processing_status IN ('pending', 'processing', 'completed', 'failed')",
            name="ck_document_version_processing_status",
        ),
        CheckConstraint(
            "publication_status IN ('draft', 'scheduled', 'published', 'superseded', 'withdrawn')",
            name="ck_document_version_publication_status",
        ),
        CheckConstraint(
            "publication_status = 'draft' OR processing_status = 'completed'",
            name="ck_document_version_publication_requires_processing",
        ),
        CheckConstraint(
            "effective_from IS NULL OR effective_to IS NULL OR effective_to > effective_from",
            name="ck_document_version_effective_dates",
        ),
        Index(
            "uq_document_versions_one_published_per_document",
            "document_id",
            unique=True,
            postgresql_where=text("publication_status = 'published'"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    version_number: Mapped[int] = mapped_column(
        nullable=False,
    )
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    storage_path: Mapped[str] = mapped_column(String(1000), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(100), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    processing_status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="pending",
    )
    publication_status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="draft",
        server_default=text("'draft'"),
    )
    uploaded_by: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    document: Mapped["Document"] = relationship(back_populates="versions")
    uploader: Mapped["User"] = relationship()

    ingestion_jobs: Mapped[list["IngestionJob"]] = relationship(
        back_populates="document_version",
    )
    extraction: Mapped["DocumentExtraction | None"] = relationship(
        back_populates="document_version",
        uselist=False,
    )
    chunks: Mapped[list["DocumentChunkRecord"]] = relationship(
        back_populates="document_version",
        order_by="DocumentChunkRecord.chunk_index",
    )
    effective_from: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    effective_to: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    published_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    superseded_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
