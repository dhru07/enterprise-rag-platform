import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import BinaryIO

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models.document import Document
from app.database.models.document_extraction import DocumentExtraction
from app.database.models.document_version import DocumentVersion
from app.database.models.ingestion_job import IngestionJob
from app.ingestion.chunking import ChunkingStrategy, TokenCounter
from app.ingestion.embeddings import EmbeddingClient
from app.ingestion.extractors.dispatcher import extract_document
from app.ingestion.indexing import index_document_version
from app.ingestion.schemas import ExtractionResult
from app.ingestion.storage import StorageBackend
from app.ingestion.validation import validate_uploaded_file
from app.ingestion.vector_store import VectorStore
from app.services.document_version_service import (
    DocumentNotActiveError,
    DocumentNotFoundError,
    DuplicateDocumentVersionError,
    create_document_version_with_job,
)

logger = logging.getLogger(__name__)


class IngestionError(Exception):
    """Base exception for ingestion pipeline orchestration errors."""


class IngestionJobNotFoundError(IngestionError):
    """Raised when the requested ingestion job does not exist."""


class InvalidIngestionStateError(IngestionError):
    """Raised when an ingestion job cannot be processed from its current state."""


class OrphanedStorageCleanupError(IngestionError):
    """Raised when DB persistence fails and orphaned file cleanup also fails."""

    def __init__(
        self,
        *,
        storage_key: str,
        original_error: Exception,
    ) -> None:
        self.storage_key = storage_key
        self.original_error = original_error
        super().__init__(
            f"Database persistence failed ({original_error}) and failed to "
            f"clean up orphaned stored object '{storage_key}'."
        )


@dataclass(frozen=True)
class IngestionResult:
    """Outcome of a completed ingestion run."""

    version: DocumentVersion
    job: IngestionJob
    extraction: DocumentExtraction


def _now() -> datetime:
    return datetime.now(UTC)


def _precheck_upload_target(
    session: Session,
    *,
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    content_hash: str,
) -> None:
    """Verify tenant ownership, active status, and duplicate hash before storing."""
    with session.begin():
        document = session.scalar(
            select(Document).where(
                Document.id == document_id,
                Document.organization_id == organization_id,
            )
        )

        if document is None:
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


def _cleanup_orphaned_storage(
    *,
    storage: StorageBackend,
    storage_key: str,
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    version_id: uuid.UUID,
    original_error: Exception,
) -> None:
    """Remove a stored original file after DB persistence fails."""
    try:
        deleted = storage.delete(storage_key)
        logger.warning(
            "Cleaned up stored file after database failure.",
            extra={
                "organization_id": str(organization_id),
                "document_id": str(document_id),
                "version_id": str(version_id),
                "storage_key": storage_key,
                "deleted": deleted,
            },
        )
    except Exception as cleanup_exc:
        logger.exception(
            "Reconciliation required: orphaned file could not be deleted.",
            extra={
                "organization_id": str(organization_id),
                "document_id": str(document_id),
                "version_id": str(version_id),
                "storage_key": storage_key,
            },
        )
        raise OrphanedStorageCleanupError(
            storage_key=storage_key,
            original_error=original_error,
        ) from cleanup_exc


def create_ingestion_upload(
    session: Session,
    *,
    storage: StorageBackend,
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    uploaded_by: uuid.UUID,
    filename: str,
    file: BinaryIO,
    version_id: uuid.UUID | None = None,
) -> tuple[DocumentVersion, IngestionJob]:
    """Validate an uploaded file, store it, and atomically create version + job.

    The caller must pass a session with no active transaction.
    """
    validated = validate_uploaded_file(filename, file)

    _precheck_upload_target(
        session,
        organization_id=organization_id,
        document_id=document_id,
        content_hash=validated.content_hash,
    )

    resolved_version_id = version_id or uuid.uuid4()

    storage_key = storage.save(
        organization_id=organization_id,
        document_id=document_id,
        version_id=resolved_version_id,
        file=file,
        extension=validated.extension,
    )

    try:
        version, job = create_document_version_with_job(
            session,
            version_id=resolved_version_id,
            organization_id=organization_id,
            document_id=document_id,
            uploaded_by=uploaded_by,
            original_filename=validated.original_filename,
            content_hash=validated.content_hash,
            storage_path=storage_key,
            mime_type=validated.mime_type,
            file_size_bytes=validated.file_size_bytes,
        )
    except Exception as db_exc:
        _cleanup_orphaned_storage(
            storage=storage,
            storage_key=storage_key,
            organization_id=organization_id,
            document_id=document_id,
            version_id=resolved_version_id,
            original_error=db_exc,
        )
        raise

    logger.info(
        "Stored document version and queued ingestion job.",
        extra={
            "organization_id": str(organization_id),
            "document_id": str(document_id),
            "version_id": str(version.id),
            "job_id": str(job.id),
            "storage_key": storage_key,
        },
    )

    return version, job


def _claim_ingestion_job(
    session: Session,
    *,
    job_id: uuid.UUID,
    organization_id: uuid.UUID | None = None,
) -> tuple[DocumentVersion, IngestionJob, DocumentExtraction | None]:
    """Transition a queued or failed job to processing, or return completed output."""
    with session.begin():
        job = session.scalar(
            select(IngestionJob)
            .where(IngestionJob.id == job_id)
            .with_for_update()
        )

        if job is None:
            raise IngestionJobNotFoundError(
                f"Ingestion job {job_id} does not exist."
            )

        version = session.scalar(
            select(DocumentVersion)
            .where(DocumentVersion.id == job.document_version_id)
            .with_for_update()
        )

        if version is None:
            raise IngestionError(
                f"Document version {job.document_version_id} for job "
                f"{job_id} does not exist."
            )

        if organization_id is not None:
            document_org_id = session.scalar(
                select(Document.organization_id).where(
                    Document.id == version.document_id
                )
            )
            if document_org_id != organization_id:
                raise IngestionJobNotFoundError(
                    f"Ingestion job {job_id} does not exist."
                )

        if job.status == "completed":
            existing_extraction = session.scalar(
                select(DocumentExtraction).where(
                    DocumentExtraction.document_version_id == version.id
                )
            )
            if existing_extraction is None:
                raise InvalidIngestionStateError(
                    f"Ingestion job {job_id} is marked completed without an "
                    f"extraction record."
                )
            return version, job, existing_extraction

        if job.status == "processing":
            raise InvalidIngestionStateError(
                f"Ingestion job {job_id} is already processing."
            )

        if job.status not in {"queued", "failed"}:
            raise InvalidIngestionStateError(
                f"Cannot process ingestion job {job_id} in state '{job.status}'."
            )

        job.status = "processing"
        job.attempts += 1
        job.started_at = _now()
        job.completed_at = None
        job.error_message = None

        version.processing_status = "processing"
        session.flush()

    return version, job, None


def _persist_extraction_success(
    session: Session,
    *,
    job_id: uuid.UUID,
    version_id: uuid.UUID,
    extraction_result: ExtractionResult,
    extractor_version: str | None,
    mark_completed: bool = True,
) -> tuple[DocumentVersion, IngestionJob, DocumentExtraction]:
    """Persist DocumentExtraction and optionally mark version + job completed."""
    pages_payload = [
        {"page_number": page.page_number, "text": page.text}
        for page in extraction_result.pages
    ]
    metadata_payload = dict(extraction_result.metadata)
    now = _now()

    with session.begin():
        job = session.scalar(
            select(IngestionJob)
            .where(IngestionJob.id == job_id)
            .with_for_update()
        )
        version = session.scalar(
            select(DocumentVersion)
            .where(DocumentVersion.id == version_id)
            .with_for_update()
        )

        if job is None or version is None:
            raise IngestionError(
                f"Missing job {job_id} or version {version_id} during completion."
            )

        extraction = session.scalar(
            select(DocumentExtraction)
            .where(DocumentExtraction.document_version_id == version_id)
            .with_for_update()
        )

        if extraction is None:
            extraction = DocumentExtraction(
                document_version_id=version_id,
                file_type=extraction_result.file_type,
                full_text=extraction_result.full_text,
                pages=pages_payload,
                extractor_metadata=metadata_payload,
                extractor_version=extractor_version,
                extracted_at=now,
            )
            session.add(extraction)
        else:
            extraction.file_type = extraction_result.file_type
            extraction.full_text = extraction_result.full_text
            extraction.pages = pages_payload
            extraction.extractor_metadata = metadata_payload
            extraction.extractor_version = extractor_version
            extraction.extracted_at = now

        if mark_completed:
            version.processing_status = "completed"
            job.status = "completed"
            job.completed_at = now
            job.error_message = None

        session.flush()

    return version, job, extraction


def _mark_job_completed(
    session: Session,
    *,
    job_id: uuid.UUID,
    version_id: uuid.UUID,
) -> tuple[DocumentVersion, IngestionJob]:
    """Mark version and job completed after extraction and indexing succeed."""
    now = _now()
    with session.begin():
        job = session.scalar(
            select(IngestionJob)
            .where(IngestionJob.id == job_id)
            .with_for_update()
        )
        version = session.scalar(
            select(DocumentVersion)
            .where(DocumentVersion.id == version_id)
            .with_for_update()
        )
        if job is None or version is None:
            raise IngestionError(
                f"Missing job {job_id} or version {version_id} during completion."
            )
        version.processing_status = "completed"
        job.status = "completed"
        job.completed_at = now
        job.error_message = None
        session.flush()
    return version, job


def _record_ingestion_failure(
    session: Session,
    *,
    job_id: uuid.UUID,
    version_id: uuid.UUID,
    error_message: str,
) -> None:
    """Record failure state on both version and job while keeping file retryable."""
    now = _now()

    with session.begin():
        job = session.scalar(
            select(IngestionJob)
            .where(IngestionJob.id == job_id)
            .with_for_update()
        )
        version = session.scalar(
            select(DocumentVersion)
            .where(DocumentVersion.id == version_id)
            .with_for_update()
        )

        if job is not None:
            job.status = "failed"
            job.error_message = error_message
            job.completed_at = now

        if version is not None:
            version.processing_status = "failed"

        session.flush()


def process_ingestion_job(
    session: Session,
    *,
    storage: StorageBackend,
    job_id: uuid.UUID,
    organization_id: uuid.UUID | None = None,
    extractor_version: str | None = "1.0",
    embedding_client: EmbeddingClient | None = None,
    vector_store: VectorStore | None = None,
    chunking_strategy: ChunkingStrategy | str | None = None,
    chunk_size_tokens: int | None = None,
    chunk_overlap_tokens: int | None = None,
    tokenizer: TokenCounter | None = None,
) -> IngestionResult:
    """Extract content from a stored document version and persist results.

    When both embedding_client and vector_store are provided, also runs chunking,
    embedding generation, and Qdrant vector indexing before marking completion.
    Idempotent for already-completed jobs and retry-safe for failed jobs.
    The caller must pass a session with no active transaction.
    """
    if (embedding_client is None) != (vector_store is None):
        raise ValueError(
            "Both embedding_client and vector_store must be provided together."
        )

    should_index = embedding_client is not None and vector_store is not None

    version, job, existing_extraction = _claim_ingestion_job(
        session,
        job_id=job_id,
        organization_id=organization_id,
    )

    if existing_extraction is not None:
        logger.info(
            "Skipping already-completed ingestion job.",
            extra={
                "job_id": str(job.id),
                "version_id": str(version.id),
                "extraction_id": str(existing_extraction.id),
            },
        )
        return IngestionResult(
            version=version,
            job=job,
            extraction=existing_extraction,
        )

    job_uuid = job.id
    version_uuid = version.id
    storage_path = version.storage_path
    original_filename = version.original_filename

    try:
        with storage.open(storage_path) as stored_file:
            extraction_result = extract_document(
                stored_file,
                original_filename,
            )

        version, job, extraction = _persist_extraction_success(
            session,
            job_id=job_uuid,
            version_id=version_uuid,
            extraction_result=extraction_result,
            extractor_version=extractor_version,
            mark_completed=not should_index,
        )

        if should_index:
            assert embedding_client is not None and vector_store is not None
            index_document_version(
                session,
                version_id=version_uuid,
                embedding_client=embedding_client,
                vector_store=vector_store,
                organization_id=organization_id,
                strategy=chunking_strategy,
                chunk_size_tokens=chunk_size_tokens,
                chunk_overlap_tokens=chunk_overlap_tokens,
                tokenizer=tokenizer,
            )
            version, job = _mark_job_completed(
                session,
                job_id=job_uuid,
                version_id=version_uuid,
            )

    except Exception as exc:
        error_message = str(exc) or exc.__class__.__name__
        logger.exception(
            "Ingestion job processing failed.",
            extra={
                "job_id": str(job_uuid),
                "version_id": str(version_uuid),
                "storage_path": storage_path,
            },
        )
        try:
            _record_ingestion_failure(
                session,
                job_id=job_uuid,
                version_id=version_uuid,
                error_message=error_message,
            )
        except Exception:
            logger.exception(
                "Failed to persist ingestion failure state.",
                extra={
                    "job_id": str(job_uuid),
                    "version_id": str(version_uuid),
                },
            )
        raise

    logger.info(
        "Completed ingestion job.",
        extra={
            "job_id": str(job.id),
            "version_id": str(version.id),
            "extraction_id": str(extraction.id),
        },
    )

    return IngestionResult(
        version=version,
        job=job,
        extraction=extraction,
    )


def ingest_document(
    session: Session,
    *,
    storage: StorageBackend,
    organization_id: uuid.UUID,
    document_id: uuid.UUID,
    uploaded_by: uuid.UUID,
    filename: str,
    file: BinaryIO,
    version_id: uuid.UUID | None = None,
    extractor_version: str | None = "1.0",
    embedding_client: EmbeddingClient | None = None,
    vector_store: VectorStore | None = None,
    chunking_strategy: ChunkingStrategy | str | None = None,
    chunk_size_tokens: int | None = None,
    chunk_overlap_tokens: int | None = None,
    tokenizer: TokenCounter | None = None,
) -> IngestionResult:
    """Run the full synchronous upload, storage, DB, extraction, and optional indexing pipeline."""
    _, job = create_ingestion_upload(
        session,
        storage=storage,
        organization_id=organization_id,
        document_id=document_id,
        uploaded_by=uploaded_by,
        filename=filename,
        file=file,
        version_id=version_id,
    )

    return process_ingestion_job(
        session,
        storage=storage,
        job_id=job.id,
        organization_id=organization_id,
        extractor_version=extractor_version,
        embedding_client=embedding_client,
        vector_store=vector_store,
        chunking_strategy=chunking_strategy,
        chunk_size_tokens=chunk_size_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
        tokenizer=tokenizer,
    )
