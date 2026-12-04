"""add document version lifecycle

Revision ID: b463d95da13a
Revises: deef1bb1a8a1
Create Date: 2026-12-02 01:10:55.127622
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b463d95da13a"
down_revision: str | Sequence[str] | None = "deef1bb1a8a1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Separate processing and publication lifecycle states."""

    # 1. Add processing_status temporarily as nullable.
    op.add_column(
        "document_versions",
        sa.Column("processing_status", sa.String(length=30), nullable=True),
    )

    # 2. Add publication_status with a safe default for existing records.
    op.add_column(
        "document_versions",
        sa.Column(
            "publication_status",
            sa.String(length=30),
            server_default=sa.text("'draft'"),
            nullable=False,
        ),
    )

    # 3. Add effective and lifecycle timestamps.
    op.add_column(
        "document_versions",
        sa.Column("effective_from", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "document_versions",
        sa.Column("effective_to", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "document_versions",
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "document_versions",
        sa.Column("superseded_at", sa.DateTime(timezone=True), nullable=True),
    )

    # 4. Backfill the new lifecycle fields from the old status.
    op.execute(
        """
        UPDATE document_versions
        SET
            processing_status = CASE status
                WHEN 'pending' THEN 'pending'
                WHEN 'processing' THEN 'processing'
                WHEN 'active' THEN 'completed'
                WHEN 'superseded' THEN 'completed'
                WHEN 'failed' THEN 'failed'
            END,
            publication_status = CASE status
                WHEN 'active' THEN 'published'
                WHEN 'superseded' THEN 'superseded'
                ELSE 'draft'
            END,
            published_at = CASE
                WHEN status = 'active' THEN created_at
                ELSE NULL
            END
        """
    )

    # 5. Make processing_status mandatory after backfill.
    op.alter_column(
        "document_versions",
        "processing_status",
        existing_type=sa.String(length=30),
        nullable=False,
    )

    # 6. Remove the old status constraint.
    op.drop_constraint(
        "ck_document_version_status",
        "document_versions",
        type_="check",
    )

    # 7. Add new lifecycle constraints.
    op.create_check_constraint(
        "ck_document_version_processing_status",
        "document_versions",
        "processing_status IN ('pending', 'processing', 'completed', 'failed')",
    )

    op.create_check_constraint(
        "ck_document_version_publication_status",
        "document_versions",
        "publication_status IN ('draft', 'scheduled', 'published', 'superseded', 'withdrawn')",
    )

    op.create_check_constraint(
        "ck_document_version_publication_requires_processing",
        "document_versions",
        "publication_status = 'draft' OR processing_status = 'completed'",
    )

    op.create_check_constraint(
        "ck_document_version_effective_dates",
        "document_versions",
        "effective_from IS NULL OR effective_to IS NULL OR effective_to > effective_from",
    )

    # 8. Enforce at most one published version per document.
    op.create_index(
        "uq_document_versions_one_published_per_document",
        "document_versions",
        ["document_id"],
        unique=True,
        postgresql_where=sa.text("publication_status = 'published'"),
    )

    # 9. Drop the old status column only after its data has been migrated.
    op.drop_column("document_versions", "status")


def downgrade() -> None:
    """Restore the previous document version status model."""

    # 1. Recreate the old status column temporarily as nullable.
    op.add_column(
        "document_versions",
        sa.Column("status", sa.String(length=30), nullable=True),
    )

    # 2. Map the new lifecycle back to the previous status vocabulary.
    # Some newer states cannot be represented exactly in the old schema.
    op.execute(
        """
        UPDATE document_versions
        SET status = CASE
            WHEN publication_status = 'published' THEN 'active'
            WHEN publication_status = 'superseded' THEN 'superseded'
            WHEN processing_status = 'failed' THEN 'failed'
            WHEN processing_status = 'processing' THEN 'processing'
            WHEN processing_status = 'pending' THEN 'pending'
            ELSE 'pending'
        END
        """
    )

    # 3. Remove the new index and constraints.
    op.drop_index(
        "uq_document_versions_one_published_per_document",
        table_name="document_versions",
    )

    op.drop_constraint(
        "ck_document_version_effective_dates",
        "document_versions",
        type_="check",
    )
    op.drop_constraint(
        "ck_document_version_publication_requires_processing",
        "document_versions",
        type_="check",
    )
    op.drop_constraint(
        "ck_document_version_publication_status",
        "document_versions",
        type_="check",
    )
    op.drop_constraint(
        "ck_document_version_processing_status",
        "document_versions",
        type_="check",
    )

    # 4. Remove the new lifecycle columns.
    op.drop_column("document_versions", "superseded_at")
    op.drop_column("document_versions", "published_at")
    op.drop_column("document_versions", "effective_to")
    op.drop_column("document_versions", "effective_from")
    op.drop_column("document_versions", "publication_status")
    op.drop_column("document_versions", "processing_status")

    # 5. Restore the old status constraint and NOT NULL requirement.
    op.create_check_constraint(
        "ck_document_version_status",
        "document_versions",
        "status IN ('pending', 'processing', 'active', 'superseded', 'failed')",
    )

    op.alter_column(
        "document_versions",
        "status",
        existing_type=sa.String(length=30),
        nullable=False,
    )
