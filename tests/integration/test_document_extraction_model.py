import uuid

import pytest
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError

from app.database.models.document_extraction import DocumentExtraction
from app.database.models.document_version import DocumentVersion
from app.services.document_version_service import create_document_version


def _create_version(db_session, sample_document, content_hash: str) -> DocumentVersion:
    return create_document_version(
        db_session,
        document_id=sample_document["document_id"],
        uploaded_by=sample_document["user_id"],
        original_filename="handbook.pdf",
        content_hash=content_hash,
        storage_path=f"test-storage/{uuid.uuid4()}.pdf",
        mime_type="application/pdf",
        file_size_bytes=2048,
    )


def test_persist_document_extraction_and_roundtrip_jsonb(
    db_session, sample_document
):
    version = _create_version(db_session, sample_document, "extract-persist-hash")

    pages_payload = [
        {"page_number": 1, "text": "Page one content."},
        {"page_number": 2, "text": "Page two content."},
    ]
    metadata_payload = {
        "title": "Employee Handbook",
        "page_count": 2,
        "empty_page_count": 0,
    }

    extraction = DocumentExtraction(
        document_version_id=version.id,
        file_type="pdf",
        full_text="Page one content.\n\nPage two content.",
        pages=pages_payload,
        extractor_metadata=metadata_payload,
        extractor_version="pymupdf-v1",
    )

    with db_session.begin():
        db_session.add(extraction)

    persisted = db_session.scalar(
        select(DocumentExtraction).where(
            DocumentExtraction.document_version_id == version.id
        )
    )

    assert persisted is not None
    assert persisted.id == extraction.id
    assert persisted.file_type == "pdf"
    assert persisted.full_text == "Page one content.\n\nPage two content."
    assert persisted.pages == pages_payload
    assert persisted.extractor_metadata == metadata_payload
    assert persisted.extractor_version == "pymupdf-v1"
    assert persisted.extracted_at is not None

    db_session.refresh(version)
    assert version.extraction is not None
    assert version.extraction.id == persisted.id
    assert persisted.document_version.id == version.id


def test_document_version_allows_only_one_extraction(
    db_session, sample_document
):
    version = _create_version(db_session, sample_document, "extract-unique-hash")

    with db_session.begin():
        db_session.add(
            DocumentExtraction(
                document_version_id=version.id,
                file_type="txt",
                full_text="First extraction",
                pages=[{"page_number": 1, "text": "First extraction"}],
                extractor_metadata={"word_count": 2},
            )
        )

    with pytest.raises(IntegrityError), db_session.begin():
        db_session.add(
            DocumentExtraction(
                document_version_id=version.id,
                file_type="txt",
                full_text="Duplicate extraction",
                pages=[{"page_number": 1, "text": "Duplicate extraction"}],
                extractor_metadata={"word_count": 2},
            )
        )


def test_empty_extracted_text_is_supported(db_session, sample_document):
    version = _create_version(db_session, sample_document, "extract-empty-hash")

    extraction = DocumentExtraction(
        document_version_id=version.id,
        file_type="pdf",
        full_text="",
        pages=[{"page_number": 1, "text": ""}],
        extractor_metadata={"page_count": 1, "empty_page_count": 1},
    )

    with db_session.begin():
        db_session.add(extraction)

    db_session.refresh(extraction)
    assert extraction.full_text == ""
    assert extraction.pages == [{"page_number": 1, "text": ""}]
    assert extraction.extractor_version is None


def test_version_cannot_be_deleted_while_extraction_exists(
    db_session, sample_document
):
    version = _create_version(db_session, sample_document, "extract-restrict-hash")

    with db_session.begin():
        db_session.add(
            DocumentExtraction(
                document_version_id=version.id,
                file_type="txt",
                full_text="Retained content",
                pages=[{"page_number": 1, "text": "Retained content"}],
                extractor_metadata={},
            )
        )

    with pytest.raises(IntegrityError), db_session.begin():
        db_session.execute(
            delete(DocumentVersion).where(DocumentVersion.id == version.id)
        )
