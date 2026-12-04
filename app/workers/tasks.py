import logging
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import redis
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.auth.audit import record_audit_event
from app.cache import QueryCache, RedisQueryCache
from app.core.config import get_settings
from app.database.models.document import Document
from app.database.models.document_version import DocumentVersion
from app.database.models.ingestion_job import IngestionJob
from app.database.postgres import SessionLocal
from app.ingestion.embeddings import EmbeddingClient, GeminiEmbeddingClient
from app.ingestion.extractors.dispatcher import UnsupportedDocumentTypeError
from app.ingestion.extractors.docx import CorruptDOCXError
from app.ingestion.extractors.pdf import (
    CorruptPDFError,
    EmptyPDFError,
    EncryptedPDFError,
)
from app.ingestion.extractors.txt import InvalidTXTEncodingError
from app.ingestion.pipeline import (
    IngestionJobNotFoundError,
    InvalidIngestionStateError,
    process_ingestion_job,
)
from app.ingestion.storage import StorageBackend
from app.ingestion.storage_backends.local import LocalStorageBackend
from app.ingestion.vector_store import QdrantVectorStore, VectorStore
from app.observability import bind_log_context, metrics, reset_log_context
from app.services.document_publication_service import (
    activate_scheduled_document_version,
)
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)

NON_RETRYABLE_INGESTION_ERRORS = (
    CorruptPDFError,
    EncryptedPDFError,
    EmptyPDFError,
    CorruptDOCXError,
    InvalidTXTEncodingError,
    UnsupportedDocumentTypeError,
    IngestionJobNotFoundError,
    InvalidIngestionStateError,
    ValueError,
)


def _now() -> datetime:
    return datetime.now(UTC)


def _default_storage() -> StorageBackend:
    return LocalStorageBackend(root=Path(get_settings().storage_root_path))


def _default_embedding_client() -> EmbeddingClient:
    settings = get_settings()
    return GeminiEmbeddingClient(
        api_key=settings.gemini_api_key,
        model=settings.gemini_embedding_model,
        dimensions=settings.gemini_embedding_dimensions,
    )


def _default_vector_store() -> VectorStore:
    settings = get_settings()
    return QdrantVectorStore(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection_name,
        dimensions=settings.gemini_embedding_dimensions,
    )


def _default_query_cache() -> QueryCache:
    client = redis.Redis.from_url(
        get_settings().redis_url,
        decode_responses=False,
    )
    return RedisQueryCache(client)


def execute_ingestion_job(
    *,
    job_id: uuid.UUID,
    organization_id: uuid.UUID | None = None,
    session_factory: sessionmaker[Session] = SessionLocal,
    storage: StorageBackend | None = None,
    embedding_client: EmbeddingClient | None = None,
    vector_store: VectorStore | None = None,
) -> dict[str, Any]:
    """Run one ingestion job using isolated dependencies."""
    resolved_storage = storage or _default_storage()
    resolved_embedder = embedding_client or _default_embedding_client()
    resolved_vector_store = vector_store or _default_vector_store()
    started = time.perf_counter()

    with session_factory() as session:
        result = process_ingestion_job(
            session,
            storage=resolved_storage,
            job_id=job_id,
            organization_id=organization_id,
            embedding_client=resolved_embedder,
            vector_store=resolved_vector_store,
        )
        metrics.record_ingestion_job(
            status=result.job.status,
            duration_seconds=time.perf_counter() - started,
        )
        return {
            "job_id": str(result.job.id),
            "version_id": str(result.version.id),
            "status": result.job.status,
            "attempts": result.job.attempts,
        }


def _record_dead_letter_event(
    *,
    session_factory: sessionmaker[Session],
    job_id: uuid.UUID,
    organization_id: uuid.UUID | None,
    error_message: str,
) -> None:
    try:
        with session_factory() as session, session.begin():
            record_audit_event(
                session,
                action="ingestion.job_dead_letter",
                outcome="failure",
                organization_id=organization_id,
                resource_type="ingestion_job",
                resource_id=job_id,
                details={"error": error_message},
            )
    except Exception:
        logger.exception(
            "Failed to write dead-letter audit event.",
            extra={"job_id": str(job_id)},
        )


@celery_app.task(
    bind=True,
    name="app.workers.tasks.process_ingestion_job_task",
    max_retries=3,
)
def process_ingestion_job_task(
    self,
    job_id: str,
    organization_id: str | None = None,
) -> dict[str, Any]:
    """Celery task executing idempotent ingestion with exponential-backoff retries."""
    parsed_job_id = uuid.UUID(job_id)
    parsed_org_id = uuid.UUID(organization_id) if organization_id else None
    tokens = bind_log_context(
        task_id=str(getattr(self.request, "id", None) or job_id),
        organization_id=organization_id,
    )

    try:
        return execute_ingestion_job(
            job_id=parsed_job_id,
            organization_id=parsed_org_id,
        )
    except NON_RETRYABLE_INGESTION_ERRORS as exc:
        metrics.record_ingestion_job(status="dead_letter")
        logger.error(
            "Permanent ingestion failure; skipping Celery retry.",
            extra={"job_id": job_id, "error": str(exc)},
        )
        _record_dead_letter_event(
            session_factory=SessionLocal,
            job_id=parsed_job_id,
            organization_id=parsed_org_id,
            error_message=str(exc),
        )
        return {
            "job_id": job_id,
            "status": "failed",
            "permanent_error": str(exc),
        }
    except Exception as exc:
        if self.request.retries >= self.max_retries:
            metrics.record_ingestion_job(status="dead_letter")
            logger.exception(
                "Ingestion job exhausted max Celery retries.",
                extra={"job_id": job_id, "retries": self.request.retries},
            )
            _record_dead_letter_event(
                session_factory=SessionLocal,
                job_id=parsed_job_id,
                organization_id=parsed_org_id,
                error_message=str(exc),
            )
            raise

        metrics.record_ingestion_job(status="failed")
        countdown = min(60, 5 * (2**self.request.retries))
        logger.warning(
            "Retrying transient ingestion job failure.",
            extra={
                "job_id": job_id,
                "retry_attempt": self.request.retries + 1,
                "countdown_seconds": countdown,
                "error": str(exc),
            },
        )
        raise self.retry(exc=exc, countdown=countdown) from exc
    finally:
        reset_log_context(tokens)


def activate_due_scheduled_versions(
    *,
    session_factory: sessionmaker[Session] = SessionLocal,
    vector_store: VectorStore | None = None,
    query_cache: QueryCache | None = None,
    now: datetime | None = None,
) -> int:
    """Activate all scheduled versions whose effective_from <= now."""
    resolved_now = now or _now()
    resolved_store = vector_store or _default_vector_store()
    resolved_cache = query_cache or _default_query_cache()

    with session_factory() as session, session.begin():
        rows = session.execute(
            select(DocumentVersion.id, Document.organization_id)
            .join(Document, DocumentVersion.document_id == Document.id)
            .where(
                Document.status == "active",
                DocumentVersion.publication_status == "scheduled",
                DocumentVersion.effective_from.is_not(None),
                DocumentVersion.effective_from <= resolved_now,
            )
        ).all()

    activated = 0
    for version_id, org_id in rows:
        try:
            with session_factory() as session:
                activate_scheduled_document_version(
                    session,
                    version_id,
                    now=resolved_now,
                    vector_store=resolved_store,
                )
            resolved_cache.invalidate_organization(org_id)
            activated += 1
        except Exception:
            logger.exception(
                "Failed to activate scheduled document version.",
                extra={
                    "version_id": str(version_id),
                    "organization_id": str(org_id),
                },
            )

    metrics.record_scheduled_activations(activated)
    return activated


@celery_app.task(name="app.workers.tasks.activate_scheduled_versions_task")
def activate_scheduled_versions_task() -> int:
    """Periodic task activating scheduled document versions."""
    return activate_due_scheduled_versions()


def recover_stale_ingestion_jobs(
    *,
    session_factory: sessionmaker[Session] = SessionLocal,
    stale_after_seconds: int | None = None,
    now: datetime | None = None,
) -> list[uuid.UUID]:
    """Mark stuck 'processing' jobs older than timeout as retryable 'failed'."""
    settings = get_settings()
    timeout = (
        stale_after_seconds
        if stale_after_seconds is not None
        else settings.stale_ingestion_timeout_seconds
    )
    resolved_now = now or _now()
    cutoff = resolved_now - timedelta(seconds=timeout)
    recovered_ids: list[uuid.UUID] = []

    with session_factory() as session, session.begin():
        stale_jobs = session.scalars(
            select(IngestionJob)
            .where(
                IngestionJob.status == "processing",
                IngestionJob.started_at.is_not(None),
                IngestionJob.started_at < cutoff,
            )
            .with_for_update()
        ).all()

        for job in stale_jobs:
            version = session.scalar(
                select(DocumentVersion)
                .where(DocumentVersion.id == job.document_version_id)
                .with_for_update()
            )
            org_id = session.scalar(
                select(Document.organization_id).where(
                    Document.id == version.document_id
                )
            ) if version is not None else None

            job.status = "failed"
            job.completed_at = resolved_now
            job.error_message = (
                f"Worker timeout: processing exceeded {timeout} seconds."
            )
            if version is not None:
                version.processing_status = "failed"

            record_audit_event(
                session,
                action="ingestion.job_recovered_stale",
                outcome="failure",
                organization_id=org_id,
                resource_type="ingestion_job",
                resource_id=job.id,
                details={"timeout_seconds": timeout},
            )
            metrics.record_ingestion_job(status="recovered_stale")
            recovered_ids.append(job.id)

        session.flush()

    return recovered_ids


@celery_app.task(name="app.workers.tasks.recover_stale_ingestion_jobs_task")
def recover_stale_ingestion_jobs_task() -> list[str]:
    """Periodic task recovering stale in-flight ingestion jobs."""
    recovered = recover_stale_ingestion_jobs()
    return [str(job_id) for job_id in recovered]
