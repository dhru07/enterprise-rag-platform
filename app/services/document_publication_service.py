
import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models.document import Document
from app.database.models.document_version import DocumentVersion
from app.ingestion.vector_store import VectorStore


class PublicationError(Exception):
    """Base exception for publication lifecycle errors."""


class DocumentVersionNotFoundError(PublicationError):
    """The requested document version does not exist."""


class InvalidPublicationStateError(PublicationError):
    """The version cannot transition from its current state."""


class EffectiveDateConflictError(PublicationError):
    """The requested effective period overlaps another version."""


class DocumentNotActiveError(PublicationError):
    """Publication is not allowed for an inactive document."""


def _now() -> datetime:
    return datetime.now(UTC)


def _overlaps(
    start_a: datetime,
    end_a: datetime | None,
    start_b: datetime,
    end_b: datetime | None,
) -> bool:
    """Check overlap between two half-open date intervals."""
    return (
        (end_a is None or start_b < end_a)
        and (end_b is None or start_a < end_b)
    )


def _lock_document_and_version(
    session: Session,
    version_id: uuid.UUID,
) -> tuple[Document, DocumentVersion]:
    """Lock the parent document before locking its version."""
    document_id = session.scalar(
        select(DocumentVersion.document_id).where(
            DocumentVersion.id == version_id
        )
    )

    if document_id is None:
        raise DocumentVersionNotFoundError(
            f"Document version {version_id} does not exist."
        )

    document = session.scalar(
        select(Document)
        .where(Document.id == document_id)
        .with_for_update()
    )

    if document is None:
        raise DocumentVersionNotFoundError(
            f"Parent document for version {version_id} does not exist."
        )

    if document.status != "active":
        raise DocumentNotActiveError(
            f"Document {document_id} is not active."
        )

    version = session.scalar(
        select(DocumentVersion)
        .where(DocumentVersion.id == version_id)
        .with_for_update()
    )

    if version is None:
        raise DocumentVersionNotFoundError(
            f"Document version {version_id} does not exist."
        )

    return document, version


def _validate_effective_period(
    session: Session,
    *,
    document_id: uuid.UUID,
    version_id: uuid.UUID,
    effective_from: datetime,
    effective_to: datetime | None,
) -> None:
    """Reject overlaps with scheduled and historical versions."""
    if effective_to is not None and effective_to <= effective_from:
        raise EffectiveDateConflictError(
            "The effective end must be later than the effective start."
        )

    existing_versions = session.scalars(
        select(DocumentVersion).where(
            DocumentVersion.document_id == document_id,
            DocumentVersion.id != version_id,
            DocumentVersion.publication_status.in_(
                ["scheduled", "superseded"]
            ),
            DocumentVersion.effective_from.is_not(None),
        )
    ).all()

    for existing in existing_versions:
        if _overlaps(
            effective_from,
            effective_to,
            existing.effective_from,
            existing.effective_to,
        ):
            raise EffectiveDateConflictError(
                f"The requested effective period overlaps version "
                f"{existing.version_number}."
            )


def _supersede_current_version(
    session: Session,
    *,
    document_id: uuid.UUID,
    new_effective_from: datetime,
    now: datetime,
) -> None:
    """Close the current published version when a replacement activates."""
    current = session.scalar(
        select(DocumentVersion)
        .where(
            DocumentVersion.document_id == document_id,
            DocumentVersion.publication_status == "published",
        )
        .with_for_update()
    )

    if current is None:
        return

    if current.effective_from is None:
        current.effective_from = current.published_at or now

    if current.effective_from >= new_effective_from:
        raise EffectiveDateConflictError(
            "The replacement cannot begin before the current "
            "published version."
        )

    if (
        current.effective_to is None
        or current.effective_to > new_effective_from
    ):
        current.effective_to = new_effective_from

    current.publication_status = "superseded"
    current.superseded_at = now

    # Persist the superseded state before publishing its replacement.
    session.flush()


def _activate_version(
    session: Session,
    *,
    document: Document,
    version: DocumentVersion,
    now: datetime,
) -> DocumentVersion:
    """Apply the shared activation logic inside an existing transaction."""
    if version.processing_status != "completed":
        raise InvalidPublicationStateError(
            "Only successfully processed versions can be published."
        )

    if version.publication_status not in ["draft", "scheduled"]:
        raise InvalidPublicationStateError(
            f"Cannot publish a version in state "
            f"{version.publication_status}."
        )

    effective_from = version.effective_from or now

    if effective_from > now:
        raise InvalidPublicationStateError(
            "The version's effective date is in the future. "
            "Schedule it instead."
        )
        
    if version.effective_to is not None and version.effective_to <= now:
        raise InvalidPublicationStateError(
            "The version's effective period has already ended."
        )

    _validate_effective_period(
        session,
        document_id=document.id,
        version_id=version.id,
        effective_from=effective_from,
        effective_to=version.effective_to,
    )

    _supersede_current_version(
        session,
        document_id=document.id,
        new_effective_from=effective_from,
        now=now,
    )

    version.effective_from = effective_from
    version.publication_status = "published"
    version.published_at = now

    session.flush()
    return version


def sync_document_publication_to_vector_store(
    session: Session,
    *,
    document_id: uuid.UUID,
    vector_store: VectorStore,
) -> None:
    """Sync publication status and effective dates for a document's versions to Qdrant."""
    with session.begin():
        document = session.scalar(
            select(Document).where(Document.id == document_id)
        )
        if document is None:
            return
        org_id = document.organization_id
        doc_status = document.status
        versions = session.scalars(
            select(DocumentVersion).where(
                DocumentVersion.document_id == document_id
            )
        ).all()
        snapshots = [
            (
                v.id,
                {
                    "document_status": doc_status,
                    "publication_status": v.publication_status,
                    "effective_from": (
                        v.effective_from.isoformat()
                        if v.effective_from is not None
                        else None
                    ),
                    "effective_to": (
                        v.effective_to.isoformat()
                        if v.effective_to is not None
                        else None
                    ),
                },
            )
            for v in versions
        ]

    for version_id, payload in snapshots:
        vector_store.set_version_payload(
            version_id,
            organization_id=org_id,
            payload=payload,
        )


def publish_document_version(
    session: Session,
    version_id: uuid.UUID,
    *,
    now: datetime | None = None,
    vector_store: VectorStore | None = None,
) -> DocumentVersion:
    """Immediately publish a completed draft version."""
    now = now or _now()

    with session.begin():
        document, version = _lock_document_and_version(
            session, version_id
        )

        if version.publication_status != "draft":
            raise InvalidPublicationStateError(
                "Only draft versions can be published directly."
            )

        _activate_version(
            session,
            document=document,
            version=version,
            now=now,
        )
        document_id = document.id

    if vector_store is not None:
        sync_document_publication_to_vector_store(
            session,
            document_id=document_id,
            vector_store=vector_store,
        )

    return version


def schedule_document_version(
    session: Session,
    version_id: uuid.UUID,
    *,
    effective_from: datetime,
    effective_to: datetime | None = None,
    now: datetime | None = None,
) -> DocumentVersion:
    """Schedule a completed draft version for a future date."""
    now = now or _now()

    if effective_from <= now:
        raise InvalidPublicationStateError(
            "A scheduled effective date must be in the future."
        )

    with session.begin():
        document, version = _lock_document_and_version(
            session, version_id
        )

        if version.processing_status != "completed":
            raise InvalidPublicationStateError(
                "Only completed versions can be scheduled."
            )

        if version.publication_status != "draft":
            raise InvalidPublicationStateError(
                "Only draft versions can be scheduled."
            )

        _validate_effective_period(
            session,
            document_id=document.id,
            version_id=version.id,
            effective_from=effective_from,
            effective_to=effective_to,
        )

        version.effective_from = effective_from
        version.effective_to = effective_to
        version.publication_status = "scheduled"

        session.flush()

    return version


def activate_scheduled_document_version(
    session: Session,
    version_id: uuid.UUID,
    *,
    now: datetime | None = None,
    vector_store: VectorStore | None = None,
) -> DocumentVersion:
    """Activate a scheduled version when its effective date arrives."""
    now = now or _now()

    with session.begin():
        document, version = _lock_document_and_version(
            session, version_id
        )

        if version.publication_status != "scheduled":
            raise InvalidPublicationStateError(
                "Only scheduled versions can be activated."
            )

        if version.effective_from is None or version.effective_from > now:
            raise InvalidPublicationStateError(
                "The scheduled effective date has not arrived."
            )

        _activate_version(
            session,
            document=document,
            version=version,
            now=now,
        )
        document_id = document.id

    if vector_store is not None:
        sync_document_publication_to_vector_store(
            session,
            document_id=document_id,
            vector_store=vector_store,
        )

    return version


def withdraw_document_version(
    session: Session,
    version_id: uuid.UUID,
    *,
    now: datetime | None = None,
    vector_store: VectorStore | None = None,
) -> DocumentVersion:
    """Withdraw a draft, scheduled, or currently published version."""
    now = now or _now()

    with session.begin():
        document, version = _lock_document_and_version(
            session, version_id
        )

        if version.publication_status not in [
            "draft",
            "scheduled",
            "published",
        ]:
            raise InvalidPublicationStateError(
                f"Cannot withdraw a version in state "
                f"{version.publication_status}."
            )

        if version.publication_status == "published":
            if version.effective_from is None:
                version.effective_from = version.published_at or now

            if version.effective_from >= now:
                raise InvalidPublicationStateError(
                    "Cannot withdraw a published version before "
                    "its effective period begins."
                )

            if version.effective_to is None or version.effective_to > now:
                version.effective_to = now

        version.publication_status = "withdrawn"
        document_id = document.id

        session.flush()

    if vector_store is not None:
        sync_document_publication_to_vector_store(
            session,
            document_id=document_id,
            vector_store=vector_store,
        )

    return version