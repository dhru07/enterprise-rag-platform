
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database.models.document import Document
from app.database.models.document_version import DocumentVersion
from app.database.models.ingestion_job import IngestionJob


class DocumentNotFoundError(Exception):
    """Raised when the requested document does not exist."""


class DocumentNotActiveError(Exception):
    """Raised when a version is uploaded to an inactive document."""


class DuplicateDocumentVersionError(Exception):
    """Raised when identical content already exists for the document."""


def _create_document_version(
    session: Session,
    *,
    document_id: uuid.UUID,
    uploaded_by: uuid.UUID,
    original_filename: str,
    content_hash: str,
    storage_path: str,
    mime_type: str,
    file_size_bytes: int,
    organization_id: uuid.UUID | None = None,
    version_id: uuid.UUID | None = None,
) -> DocumentVersion:
    """Create a version inside an existing transaction."""

    document = session.scalar(
        select(Document)
        .where(Document.id == document_id)
        .with_for_update()
    )

    if document is None or (
        organization_id is not None
        and document.organization_id != organization_id
    ):
        raise DocumentNotFoundError(
            f"Document {document_id} does not exist."
        )

    if document.status != "active":
        raise DocumentNotActiveError(
            f"Document {document_id} is not active."
        )

    existing_version = session.scalar(
        select(DocumentVersion.id).where(
            DocumentVersion.document_id == document_id,
            DocumentVersion.content_hash == content_hash,
        )
    )

    if existing_version is not None:
        raise DuplicateDocumentVersionError(
            "This content already exists as a version of this document."
        )

    current_max = session.scalar(
        select(func.max(DocumentVersion.version_number)).where(
            DocumentVersion.document_id == document_id
        )
    )

    version = DocumentVersion(
        id=version_id or uuid.uuid4(),
        document_id=document_id,
        version_number=(current_max or 0) + 1,
        original_filename=original_filename,
        content_hash=content_hash,
        storage_path=storage_path,
        mime_type=mime_type,
        file_size_bytes=file_size_bytes,
        processing_status="pending",
        publication_status="draft",
        uploaded_by=uploaded_by,
    )

    session.add(version)
    session.flush()

    return version


def create_document_version(
    session: Session,
    *,
    document_id: uuid.UUID,
    uploaded_by: uuid.UUID,
    original_filename: str,
    content_hash: str,
    storage_path: str,
    mime_type: str,
    file_size_bytes: int,
    organization_id: uuid.UUID | None = None,
) -> DocumentVersion:
    """Create a pending document version.

    The caller must pass a session with no active transaction.
    This function owns the transaction.
    """
    with session.begin():
        version = _create_document_version(
            session,
            document_id=document_id,
            uploaded_by=uploaded_by,
            original_filename=original_filename,
            content_hash=content_hash,
            storage_path=storage_path,
            mime_type=mime_type,
            file_size_bytes=file_size_bytes,
            organization_id=organization_id,
        )

    return version


def create_document_version_with_job(
    session: Session,
    *,
    version_id: uuid.UUID,
    document_id: uuid.UUID,
    uploaded_by: uuid.UUID,
    original_filename: str,
    content_hash: str,
    storage_path: str,
    mime_type: str,
    file_size_bytes: int,
    organization_id: uuid.UUID | None = None,
) -> tuple[DocumentVersion, IngestionJob]:
    """Atomically create a document version and its ingestion job.

    The caller must pass a session with no active transaction.
    Both records are committed or rolled back together.
    """
    with session.begin():
        version = _create_document_version(
            session,
            version_id=version_id,
            document_id=document_id,
            uploaded_by=uploaded_by,
            original_filename=original_filename,
            content_hash=content_hash,
            storage_path=storage_path,
            mime_type=mime_type,
            file_size_bytes=file_size_bytes,
            organization_id=organization_id,
        )

        job = IngestionJob(
            document_version_id=version.id,
            status="queued",
            attempts=0,
        )

        session.add(job)
        session.flush()

    return version, job
