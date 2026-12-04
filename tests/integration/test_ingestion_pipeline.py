import io
import uuid

import pymupdf
import pytest
from docx import Document as DocxDocument
from sqlalchemy import select

from app.database.models.document_extraction import DocumentExtraction
from app.database.models.document_version import DocumentVersion
from app.database.models.ingestion_job import IngestionJob
from app.ingestion.extractors.pdf import CorruptPDFError
from app.ingestion.pipeline import (
    IngestionJobNotFoundError,
    OrphanedStorageCleanupError,
    create_ingestion_upload,
    ingest_document,
    process_ingestion_job,
)
from app.ingestion.storage_backends.local import LocalStorageBackend
from app.services.document_version_service import (
    DocumentNotFoundError,
    DuplicateDocumentVersionError,
)


def _build_pdf_bytes(pages: list[str]) -> io.BytesIO:
    document = pymupdf.open()
    for page_text in pages:
        page = document.new_page()
        page.insert_text((72, 72), page_text)

    buffer = io.BytesIO()
    document.save(buffer)
    document.close()
    buffer.seek(0)
    return buffer


def _build_docx_bytes(text: str) -> io.BytesIO:
    document = DocxDocument()
    document.add_heading("Policy", level=1)
    document.add_paragraph(text)

    buffer = io.BytesIO()
    document.save(buffer)
    buffer.seek(0)
    return buffer


@pytest.fixture
def local_storage(tmp_path) -> LocalStorageBackend:
    return LocalStorageBackend(root=tmp_path / "storage")


def test_ingest_pdf_end_to_end(db_session, sample_document, local_storage):
    pdf_stream = _build_pdf_bytes(["First page policy.", "Second page details."])

    result = ingest_document(
        db_session,
        storage=local_storage,
        organization_id=sample_document["organization_id"],
        document_id=sample_document["document_id"],
        uploaded_by=sample_document["user_id"],
        filename="policy.pdf",
        file=pdf_stream,
    )

    assert local_storage.exists(result.version.storage_path)
    assert result.version.version_number == 1
    assert result.version.processing_status == "completed"
    assert result.version.publication_status == "draft"
    assert result.version.mime_type == "application/pdf"

    assert result.job.status == "completed"
    assert result.job.attempts == 1
    assert result.job.started_at is not None
    assert result.job.completed_at is not None
    assert result.job.error_message is None

    assert result.extraction.document_version_id == result.version.id
    assert result.extraction.file_type == "pdf"
    assert "First page policy." in result.extraction.full_text
    assert "Second page details." in result.extraction.full_text
    assert len(result.extraction.pages) == 2
    assert result.extraction.extractor_metadata["page_count"] == 2


def test_ingest_docx_and_txt_versions(db_session, sample_document, local_storage):
    docx_result = ingest_document(
        db_session,
        storage=local_storage,
        organization_id=sample_document["organization_id"],
        document_id=sample_document["document_id"],
        uploaded_by=sample_document["user_id"],
        filename="guide.docx",
        file=_build_docx_bytes("Enterprise DOCX body."),
    )
    txt_result = ingest_document(
        db_session,
        storage=local_storage,
        organization_id=sample_document["organization_id"],
        document_id=sample_document["document_id"],
        uploaded_by=sample_document["user_id"],
        filename="notes.txt",
        file=io.BytesIO(b"Plain text guidance."),
    )

    assert docx_result.version.version_number == 1
    assert docx_result.extraction.file_type == "docx"
    assert "Enterprise DOCX body." in docx_result.extraction.full_text

    assert txt_result.version.version_number == 2
    assert txt_result.extraction.file_type == "txt"
    assert txt_result.extraction.full_text == "Plain text guidance."


def test_cross_tenant_upload_is_rejected_without_storing_file(
    db_session, sample_document, local_storage
):
    wrong_org_id = uuid.uuid4()

    with pytest.raises(DocumentNotFoundError):
        ingest_document(
            db_session,
            storage=local_storage,
            organization_id=wrong_org_id,
            document_id=sample_document["document_id"],
            uploaded_by=sample_document["user_id"],
            filename="secret.txt",
            file=io.BytesIO(b"Cross-tenant attempt"),
        )

    assert list(local_storage.root.rglob("original.*")) == []


def test_cross_tenant_job_processing_is_rejected(
    db_session, sample_document, local_storage
):
    _, job = create_ingestion_upload(
        db_session,
        storage=local_storage,
        organization_id=sample_document["organization_id"],
        document_id=sample_document["document_id"],
        uploaded_by=sample_document["user_id"],
        filename="tenant.txt",
        file=io.BytesIO(b"Tenant-owned content"),
    )

    with pytest.raises(IngestionJobNotFoundError):
        process_ingestion_job(
            db_session,
            storage=local_storage,
            job_id=job.id,
            organization_id=uuid.uuid4(),
        )

    db_session.refresh(job)
    assert job.status == "queued"
    assert job.attempts == 0


def test_duplicate_upload_is_rejected_without_orphan_file(
    db_session, sample_document, local_storage
):
    content = b"Repeated policy content"

    ingest_document(
        db_session,
        storage=local_storage,
        organization_id=sample_document["organization_id"],
        document_id=sample_document["document_id"],
        uploaded_by=sample_document["user_id"],
        filename="policy.txt",
        file=io.BytesIO(content),
    )

    with pytest.raises(DuplicateDocumentVersionError):
        ingest_document(
            db_session,
            storage=local_storage,
            organization_id=sample_document["organization_id"],
            document_id=sample_document["document_id"],
            uploaded_by=sample_document["user_id"],
            filename="policy-copy.txt",
            file=io.BytesIO(content),
        )

    stored_files = list(local_storage.root.rglob("original.*"))
    assert len(stored_files) == 1


def test_db_failure_after_storage_cleans_up_orphaned_file(
    db_session, sample_document, local_storage, monkeypatch
):
    def fail_db_creation(*args, **kwargs):
        raise RuntimeError("Simulated database outage")

    monkeypatch.setattr(
        "app.ingestion.pipeline.create_document_version_with_job",
        fail_db_creation,
    )

    with pytest.raises(RuntimeError, match="Simulated database outage"):
        create_ingestion_upload(
            db_session,
            storage=local_storage,
            organization_id=sample_document["organization_id"],
            document_id=sample_document["document_id"],
            uploaded_by=sample_document["user_id"],
            filename="cleanup.txt",
            file=io.BytesIO(b"Cleanup on DB failure"),
        )

    assert list(local_storage.root.rglob("original.*")) == []


def test_orphan_cleanup_failure_is_not_silently_ignored(
    db_session, sample_document, local_storage, monkeypatch
):
    def fail_db_creation(*args, **kwargs):
        raise RuntimeError("Simulated database outage")

    def fail_delete(storage_key: str) -> bool:
        raise OSError("Disk permission error")

    monkeypatch.setattr(
        "app.ingestion.pipeline.create_document_version_with_job",
        fail_db_creation,
    )
    monkeypatch.setattr(local_storage, "delete", fail_delete)

    with pytest.raises(OrphanedStorageCleanupError) as exc_info:
        create_ingestion_upload(
            db_session,
            storage=local_storage,
            organization_id=sample_document["organization_id"],
            document_id=sample_document["document_id"],
            uploaded_by=sample_document["user_id"],
            filename="orphan.txt",
            file=io.BytesIO(b"Orphaned file test"),
        )

    assert exc_info.value.storage_key.endswith("/original.txt")
    assert isinstance(exc_info.value.original_error, RuntimeError)
    assert local_storage.exists(exc_info.value.storage_key)


def test_extraction_failure_preserves_file_and_records_failed_state(
    db_session, sample_document, local_storage
):
    # Passes %PDF- signature validation but fails PyMuPDF extraction.
    corrupt_pdf = io.BytesIO(b"%PDF-1.4\nnot-actually-valid-pdf-objects")

    with pytest.raises(CorruptPDFError):
        ingest_document(
            db_session,
            storage=local_storage,
            organization_id=sample_document["organization_id"],
            document_id=sample_document["document_id"],
            uploaded_by=sample_document["user_id"],
            filename="corrupt.pdf",
            file=corrupt_pdf,
        )

    version = db_session.scalar(
        select(DocumentVersion).where(
            DocumentVersion.document_id == sample_document["document_id"]
        )
    )
    assert version is not None
    assert version.processing_status == "failed"
    assert local_storage.exists(version.storage_path)

    job = db_session.scalar(
        select(IngestionJob).where(
            IngestionJob.document_version_id == version.id
        )
    )
    assert job is not None
    assert job.status == "failed"
    assert job.attempts == 1
    assert job.error_message
    assert job.completed_at is not None

    extraction = db_session.scalar(
        select(DocumentExtraction).where(
            DocumentExtraction.document_version_id == version.id
        )
    )
    assert extraction is None


def test_failed_job_is_retryable_and_completed_job_is_idempotent(
    db_session, sample_document, local_storage, monkeypatch
):
    version, job = create_ingestion_upload(
        db_session,
        storage=local_storage,
        organization_id=sample_document["organization_id"],
        document_id=sample_document["document_id"],
        uploaded_by=sample_document["user_id"],
        filename="retry.txt",
        file=io.BytesIO(b"Recoverable document content"),
    )

    original_open = local_storage.open

    def fail_open_once(storage_key: str):
        raise OSError("Transient storage read error")

    monkeypatch.setattr(local_storage, "open", fail_open_once)

    with pytest.raises(OSError, match="Transient storage read error"):
        process_ingestion_job(
            db_session,
            storage=local_storage,
            job_id=job.id,
        )

    db_session.refresh(job)
    db_session.refresh(version)
    assert job.status == "failed"
    assert job.attempts == 1
    assert version.processing_status == "failed"
    db_session.commit()

    # Restore storage access and retry the same job.
    monkeypatch.setattr(local_storage, "open", original_open)

    retried = process_ingestion_job(
        db_session,
        storage=local_storage,
        job_id=job.id,
    )
    assert retried.job.status == "completed"
    assert retried.job.attempts == 2
    assert retried.version.processing_status == "completed"
    assert retried.extraction.full_text == "Recoverable document content"

    # Re-running an already-completed job is idempotent.
    second_run = process_ingestion_job(
        db_session,
        storage=local_storage,
        job_id=job.id,
    )
    assert second_run.job.status == "completed"
    assert second_run.job.attempts == 2
    assert second_run.extraction.id == retried.extraction.id


def test_extraction_persistence_failure_does_not_complete_job(
    db_session, sample_document, local_storage, monkeypatch
):
    version, job = create_ingestion_upload(
        db_session,
        storage=local_storage,
        organization_id=sample_document["organization_id"],
        document_id=sample_document["document_id"],
        uploaded_by=sample_document["user_id"],
        filename="db-fail.txt",
        file=io.BytesIO(b"Content whose extraction flush fails"),
    )

    original_flush = db_session.flush
    flush_calls = 0

    def fail_on_second_flush(*args, **kwargs):
        nonlocal flush_calls
        flush_calls += 1
        # Flush 1 is _claim_ingestion_job; flush 2 is _persist_extraction_success.
        if flush_calls == 2:
            raise RuntimeError("Simulated extraction persistence failure")
        return original_flush(*args, **kwargs)

    monkeypatch.setattr(db_session, "flush", fail_on_second_flush)

    with pytest.raises(
        RuntimeError,
        match="Simulated extraction persistence failure",
    ):
        process_ingestion_job(
            db_session,
            storage=local_storage,
            job_id=job.id,
        )

    db_session.refresh(job)
    db_session.refresh(version)
    assert job.status == "failed"
    assert "Simulated extraction persistence failure" in (job.error_message or "")
    assert version.processing_status == "failed"
    assert local_storage.exists(version.storage_path)

    extraction = db_session.scalar(
        select(DocumentExtraction).where(
            DocumentExtraction.document_version_id == version.id
        )
    )
    assert extraction is None
    db_session.commit()

    # Restore normal flushing and verify the job can recover on retry.
    monkeypatch.setattr(db_session, "flush", original_flush)
    recovered = process_ingestion_job(
        db_session,
        storage=local_storage,
        job_id=job.id,
    )
    assert recovered.job.status == "completed"
    assert recovered.job.attempts == 2
    assert recovered.extraction.full_text == "Content whose extraction flush fails"
