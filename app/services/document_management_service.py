import uuid
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.audit import record_audit_event
from app.auth.permissions import (
    KNOWLEDGE_MANAGEMENT_ROLES,
    DocumentAccessDeniedError,
    can_access_document,
    require_org_role,
    resolve_allowed_document_ids,
)
from app.database.models.document import Document
from app.database.models.document_version import DocumentVersion
from app.database.models.ingestion_job import IngestionJob
from app.ingestion.vector_store import VectorStore
from app.services.document_publication_service import (
    sync_document_publication_to_vector_store,
)


class DocumentManagementError(Exception):
    """Base exception for tenant document management operations."""


class DocumentNotFoundInTenantError(DocumentManagementError):
    """Raised when a document, version, or job does not exist in tenant."""


def create_document(
    session: Session,
    *,
    organization_id: uuid.UUID,
    created_by: uuid.UUID,
    title: str,
    visibility: Literal["organization", "restricted"] = "organization",
) -> Document:
    """Create an active document inside an organization."""
    require_org_role(
        session,
        user_id=created_by,
        organization_id=organization_id,
        allowed_roles=KNOWLEDGE_MANAGEMENT_ROLES,
    )

    def _create() -> Document:
        document = Document(
            organization_id=organization_id,
            title=title.strip(),
            status="active",
            visibility=visibility,
            created_by=created_by,
        )
        session.add(document)
        session.flush()

        record_audit_event(
            session,
            action="document.created",
            outcome="success",
            organization_id=organization_id,
            actor_user_id=created_by,
            resource_type="document",
            resource_id=document.id,
            details={"visibility": visibility},
        )
        return document

    if session.in_transaction():
        return _create()
    with session.begin():
        return _create()


def list_accessible_documents(
    session: Session,
    *,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
) -> list[Document]:
    """List active documents in organization_id that user_id may access."""
    allowed_ids = resolve_allowed_document_ids(
        session,
        user_id=user_id,
        organization_id=organization_id,
    )
    if not allowed_ids:
        return []

    stmt = (
        select(Document)
        .where(
            Document.organization_id == organization_id,
            Document.id.in_(allowed_ids),
            Document.status == "active",
        )
        .order_by(Document.created_at.desc())
    )
    if session.in_transaction():
        return list(session.scalars(stmt).all())
    with session.begin():
        return list(session.scalars(stmt).all())


def get_accessible_document(
    session: Session,
    *,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    document_id: uuid.UUID,
) -> Document:
    """Return a document only if it exists in tenant and user is authorized."""
    if not can_access_document(
        session,
        user_id=user_id,
        organization_id=organization_id,
        document_id=document_id,
    ):
        raise DocumentAccessDeniedError(
            f"Document {document_id} is not accessible."
        )

    stmt = select(Document).where(
        Document.id == document_id,
        Document.organization_id == organization_id,
    )
    if session.in_transaction():
        document = session.scalar(stmt)
    else:
        with session.begin():
            document = session.scalar(stmt)

    if document is None:
        raise DocumentNotFoundInTenantError(
            f"Document {document_id} does not exist."
        )
    return document


def list_document_versions_for_user(
    session: Session,
    *,
    organization_id: uuid.UUID,
    user_id: uuid.UUID,
    document_id: uuid.UUID,
) -> list[DocumentVersion]:
    """List versions of an authorized document."""
    get_accessible_document(
        session,
        organization_id=organization_id,
        user_id=user_id,
        document_id=document_id,
    )
    stmt = (
        select(DocumentVersion)
        .where(DocumentVersion.document_id == document_id)
        .order_by(DocumentVersion.version_number.desc())
    )
    if session.in_transaction():
        return list(session.scalars(stmt).all())
    with session.begin():
        return list(session.scalars(stmt).all())


def update_document_status(
    session: Session,
    *,
    organization_id: uuid.UUID,
    actor_user_id: uuid.UUID,
    document_id: uuid.UUID,
    new_status: Literal["active", "archived", "deleted"],
    vector_store: VectorStore | None = None,
) -> Document:
    """Transition document status and sync document_status to Qdrant."""
    require_org_role(
        session,
        user_id=actor_user_id,
        organization_id=organization_id,
        allowed_roles=KNOWLEDGE_MANAGEMENT_ROLES,
    )

    def _update() -> Document:
        document = session.scalar(
            select(Document)
            .where(
                Document.id == document_id,
                Document.organization_id == organization_id,
            )
            .with_for_update()
        )
        if document is None:
            raise DocumentNotFoundInTenantError(
                f"Document {document_id} does not exist."
            )
        document.status = new_status
        session.flush()
        record_audit_event(
            session,
            action="document.status_updated",
            outcome="success",
            organization_id=organization_id,
            actor_user_id=actor_user_id,
            resource_type="document",
            resource_id=document_id,
            details={"status": new_status},
        )
        return document

    if session.in_transaction():
        document = _update()
    else:
        with session.begin():
            document = _update()

    if vector_store is not None:
        sync_document_publication_to_vector_store(
            session,
            document_id=document_id,
            vector_store=vector_store,
        )

    return document


def assert_version_belongs_to_tenant(
    session: Session,
    *,
    organization_id: uuid.UUID,
    version_id: uuid.UUID,
) -> DocumentVersion:
    """Verify a DocumentVersion exists inside organization_id."""
    stmt = (
        select(DocumentVersion)
        .join(Document, DocumentVersion.document_id == Document.id)
        .where(
            DocumentVersion.id == version_id,
            Document.organization_id == organization_id,
        )
    )
    if session.in_transaction():
        version = session.scalar(stmt)
    else:
        with session.begin():
            version = session.scalar(stmt)

    if version is None:
        raise DocumentNotFoundInTenantError(
            f"Document version {version_id} does not exist."
        )
    return version


def get_ingestion_job_for_tenant(
    session: Session,
    *,
    organization_id: uuid.UUID,
    job_id: uuid.UUID,
) -> IngestionJob:
    """Return an IngestionJob only if its parent document belongs to organization_id."""
    stmt = (
        select(IngestionJob)
        .join(
            DocumentVersion,
            IngestionJob.document_version_id == DocumentVersion.id,
        )
        .join(Document, DocumentVersion.document_id == Document.id)
        .where(
            IngestionJob.id == job_id,
            Document.organization_id == organization_id,
        )
    )
    if session.in_transaction():
        job = session.scalar(stmt)
    else:
        with session.begin():
            job = session.scalar(stmt)

    if job is None:
        raise DocumentNotFoundInTenantError(
            f"Ingestion job {job_id} does not exist."
        )
    return job
