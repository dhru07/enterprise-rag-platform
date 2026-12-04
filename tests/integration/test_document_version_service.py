import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Barrier

import pytest
from sqlalchemy import select

from app.database.models.document import Document
from app.database.models.document_version import DocumentVersion
from app.database.models.ingestion_job import IngestionJob
from app.services.document_publication_service import (
    EffectiveDateConflictError,
    InvalidPublicationStateError,
    activate_scheduled_document_version,
    publish_document_version,
    schedule_document_version,
    withdraw_document_version,
)
from app.services.document_version_service import (
    DocumentNotActiveError,
    DocumentNotFoundError,
    DuplicateDocumentVersionError,
    create_document_version,
    create_document_version_with_job,
)


def version_payload(document_id, uploaded_by, content_hash):
    return {
        "document_id": document_id,
        "uploaded_by": uploaded_by,
        "original_filename": "policy.pdf",
        "content_hash": content_hash,
        "storage_path": f"test-storage/{uuid.uuid4()}.pdf",
        "mime_type": "application/pdf",
        "file_size_bytes": 1024,
    }

def create_completed_version(
    session,
    sample_document,
    content_hash,
):
    """Create a version and simulate successful document processing."""
    version = create_document_version(
        session,
        **version_payload(
            sample_document["document_id"],
            sample_document["user_id"],
            content_hash,
        ),
    )

    version.processing_status = "completed"
    session.commit()

    return version

def test_first_document_version_is_numbered_one(
    db_session, sample_document
):
    payload = version_payload(
        sample_document["document_id"],
        sample_document["user_id"],
        "hash-version-one",
    )

    version = create_document_version(db_session, **payload)

    assert version.version_number == 1
    assert version.processing_status == "pending"
    assert version.publication_status == "draft"


def test_second_document_version_increments_number(
    db_session, sample_document
):
    document_id = sample_document["document_id"]
    user_id = sample_document["user_id"]

    first = create_document_version(
        db_session,
        **version_payload(document_id, user_id, "hash-one"),
    )
    second = create_document_version(
        db_session,
        **version_payload(document_id, user_id, "hash-two"),
    )

    assert first.version_number == 1
    assert second.version_number == 2


def test_duplicate_content_is_rejected(
    db_session, sample_document
):
    document_id = sample_document["document_id"]
    user_id = sample_document["user_id"]

    payload = version_payload(document_id, user_id, "same-content-hash")

    create_document_version(db_session, **payload)

    with pytest.raises(DuplicateDocumentVersionError):
        create_document_version(db_session, **payload)


def test_missing_document_is_rejected(db_session, sample_document):
    payload = version_payload(
        uuid.uuid4(),
        sample_document["user_id"],
        "missing-document-hash",
    )

    with pytest.raises(DocumentNotFoundError):
        create_document_version(db_session, **payload)


def test_inactive_document_rejects_new_version(
    db_session, sample_document
):
    document_id = sample_document["document_id"]

    document = db_session.get(Document, document_id)
    document.status = "archived"
    db_session.commit()

    payload = version_payload(
        document_id,
        sample_document["user_id"],
        "archived-document-hash",
    )

    with pytest.raises(DocumentNotActiveError):
        create_document_version(db_session, **payload)
        

def test_concurrent_uploads_receive_distinct_version_numbers(
    db_session_factory, sample_document
):
    document_id = sample_document["document_id"]
    user_id = sample_document["user_id"]
    start_barrier = Barrier(2)

    def upload(content_hash):
        with db_session_factory() as session:
            start_barrier.wait(timeout=10)

            return create_document_version(
                session,
                **version_payload(document_id, user_id, content_hash),
            )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = executor.submit(upload, "concurrent-hash-one")
        second_future = executor.submit(upload, "concurrent-hash-two")

        first_version = first_future.result(timeout=30)
        second_version = second_future.result(timeout=30)

    assigned_numbers = sorted(
        [first_version.version_number, second_version.version_number]
    )

    assert assigned_numbers == [1, 2]


def test_publish_completed_version(db_session, sample_document):
    now = datetime(2026, 1, 1, tzinfo=UTC)

    version = create_completed_version(
        db_session, sample_document, "publish-hash"
    )

    published = publish_document_version(
        db_session, version.id, now=now
    )

    assert published.publication_status == "published"
    assert published.processing_status == "completed"
    assert published.effective_from == now
    assert published.published_at == now


def test_unprocessed_version_cannot_be_published(
    db_session, sample_document
):
    version = create_document_version(
        db_session,
        **version_payload(
            sample_document["document_id"],
            sample_document["user_id"],
            "unprocessed-hash",
        ),
    )

    with pytest.raises(InvalidPublicationStateError):
        publish_document_version(
            db_session,
            version.id,
            now=datetime(2026, 1, 1, tzinfo=UTC),
        )


def test_publishing_replacement_supersedes_previous_version(
    db_session, sample_document
):
    first_date = datetime(2026, 1, 1, tzinfo=UTC)
    replacement_date = datetime(2026, 2, 1, tzinfo=UTC)

    first = create_completed_version(
        db_session, sample_document, "first-published-hash"
    )
    second = create_completed_version(
        db_session, sample_document, "second-published-hash"
    )

    publish_document_version(db_session, first.id, now=first_date)
    publish_document_version(db_session, second.id, now=replacement_date)

    db_session.refresh(first)
    db_session.refresh(second)

    assert first.publication_status == "superseded"
    assert first.effective_to == replacement_date
    assert first.superseded_at == replacement_date

    assert second.publication_status == "published"
    assert second.effective_from == replacement_date


def test_schedule_and_activate_version(
    db_session, sample_document
):
    initial_date = datetime(2026, 1, 1, tzinfo=UTC)
    schedule_date = datetime(2026, 2, 1, tzinfo=UTC)

    first = create_completed_version(
        db_session, sample_document, "current-version-hash"
    )
    second = create_completed_version(
        db_session, sample_document, "scheduled-version-hash"
    )

    publish_document_version(db_session, first.id, now=initial_date)

    second_id = second.id
    
    scheduled = schedule_document_version(
        db_session,
        second_id,
        effective_from=schedule_date,
        now=datetime(2026, 1, 15, tzinfo=UTC),
    )

    assert scheduled.publication_status == "scheduled"
    db_session.commit()
    
    with pytest.raises(InvalidPublicationStateError):
        activate_scheduled_document_version(
            db_session,
            second_id,
            now=datetime(2026, 1, 31, tzinfo=UTC),
        )

    activate_scheduled_document_version(
        db_session,
        second_id,
        now=schedule_date,
    )

    db_session.refresh(first)
    db_session.refresh(second)

    assert first.publication_status == "superseded"
    assert first.effective_to == schedule_date
    assert second.publication_status == "published"


def test_overlapping_scheduled_periods_are_rejected(
    db_session, sample_document
):
    first = create_completed_version(
        db_session, sample_document, "scheduled-one-hash"
    )
    second = create_completed_version(
        db_session, sample_document, "scheduled-two-hash"
    )

    schedule_document_version(
        db_session,
        first.id,
        effective_from=datetime(2026, 2, 1, tzinfo=UTC),
        effective_to=datetime(2026, 3, 1, tzinfo=UTC),
        now=datetime(2026, 1, 1, tzinfo=UTC),
    )

    with pytest.raises(EffectiveDateConflictError):
        schedule_document_version(
            db_session,
            second.id,
            effective_from=datetime(2026, 2, 15, tzinfo=UTC),
            effective_to=datetime(2026, 4, 1, tzinfo=UTC),
            now=datetime(2026, 1, 1, tzinfo=UTC),
        )


def test_withdraw_published_version(
    db_session, sample_document
):
    publish_date = datetime(2026, 1, 1, tzinfo=UTC)
    withdrawal_date = datetime(2026, 2, 1, tzinfo=UTC)

    version = create_completed_version(
        db_session, sample_document, "withdraw-hash"
    )

    publish_document_version(
        db_session, version.id, now=publish_date
    )

    withdrawn = withdraw_document_version(
        db_session, version.id, now=withdrawal_date
    )

    assert withdrawn.publication_status == "withdrawn"
    assert withdrawn.effective_to == withdrawal_date
    
def test_expired_scheduled_version_cannot_be_activated(
    db_session, sample_document
):
    start_date = datetime(2026, 2, 1, tzinfo=UTC)
    end_date = datetime(2026, 3, 1, tzinfo=UTC)

    version = create_completed_version(
        db_session,
        sample_document,
        "expired-scheduled-version-hash",
    )
    version_id = version.id

    schedule_document_version(
        db_session,
        version_id,
        effective_from=start_date,
        effective_to=end_date,
        now=datetime(2026, 1, 15, tzinfo=UTC),
    )

    with pytest.raises(
        InvalidPublicationStateError,
        match="effective period has already ended",
    ):
        activate_scheduled_document_version(
            db_session,
            version_id,
            now=end_date,
        )
        

def test_version_and_ingestion_job_are_created_together(
    db_session, sample_document
):
    version_id = uuid.uuid4()

    version, job = create_document_version_with_job(
        db_session,
        version_id=version_id,
        **version_payload(
            sample_document["document_id"],
            sample_document["user_id"],
            "atomic-creation-hash",
        ),
    )

    assert version.id == version_id
    assert version.version_number == 1
    assert version.processing_status == "pending"

    assert job.document_version_id == version.id
    assert job.status == "queued"
    assert job.attempts == 0


def test_duplicate_content_does_not_create_another_job(
    db_session, sample_document
):
    payload = version_payload(
        sample_document["document_id"],
        sample_document["user_id"],
        "atomic-duplicate-hash",
    )

    create_document_version_with_job(
        db_session,
        version_id=uuid.uuid4(),
        **payload,
    )

    with pytest.raises(DuplicateDocumentVersionError):
        create_document_version_with_job(
            db_session,
            version_id=uuid.uuid4(),
            **payload,
        )

    versions = db_session.scalars(
        select(DocumentVersion).where(
            DocumentVersion.document_id
            == sample_document["document_id"]
        )
    ).all()

    jobs = db_session.scalars(
        select(IngestionJob).where(
            IngestionJob.document_version_id.in_(
                [version.id for version in versions]
            )
        )
    ).all()

    assert len(versions) == 1
    assert len(jobs) == 1


def test_version_insert_rolls_back_if_job_creation_fails(
    db_session, sample_document, monkeypatch
):
    original_flush = db_session.flush
    flush_count = 0

    def fail_second_flush(*args, **kwargs):
        nonlocal flush_count
        flush_count += 1

        if flush_count == 2:
            raise RuntimeError("Simulated ingestion job creation failure")

        return original_flush(*args, **kwargs)

    monkeypatch.setattr(db_session, "flush", fail_second_flush)

    with pytest.raises(
        RuntimeError,
        match="Simulated ingestion job creation failure",
    ):
        create_document_version_with_job(
            db_session,
            version_id=uuid.uuid4(),
            **version_payload(
                sample_document["document_id"],
                sample_document["user_id"],
                "rollback-test-hash",
            ),
        )

    # The failed transaction must not leave a document version behind.
    versions = db_session.scalars(
        select(DocumentVersion).where(
            DocumentVersion.document_id
            == sample_document["document_id"]
        )
    ).all()

    assert versions == []


def test_supplied_version_id_is_used_for_ingestion_job(
    db_session, sample_document
):
    version_id = uuid.uuid4()

    version, job = create_document_version_with_job(
        db_session,
        version_id=version_id,
        **version_payload(
            sample_document["document_id"],
            sample_document["user_id"],
            "supplied-id-test-hash",
        ),
    )

    assert version.id == version_id
    assert job.document_version_id == version_id
