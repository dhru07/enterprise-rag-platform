
import io
from uuid import uuid4

import pytest

from app.ingestion.storage_backends.local import (
    LocalStorageBackend,
    StorageObjectAlreadyExistsError,
)


@pytest.fixture
def storage(tmp_path):
    return LocalStorageBackend(root=tmp_path / "document-storage")


@pytest.fixture
def document_ids():
    return {
        "organization": uuid4(),
        "document": uuid4(),
        "version": uuid4(),
    }


def save_sample(storage, document_ids, content=b"Enterprise document"):
    return storage.save(
        organization_id=document_ids["organization"],
        document_id=document_ids["document"],
        version_id=document_ids["version"],
        file=io.BytesIO(content),
        extension=".txt",
    )


def test_save_document(storage, document_ids):
    storage_key = save_sample(storage, document_ids)

    assert storage.exists(storage_key)
    assert storage_key.endswith("/original.txt")


def test_read_saved_document(storage, document_ids):
    content = b"Confidential enterprise document"
    storage_key = save_sample(storage, document_ids, content)

    with storage.open(storage_key) as stored_file:
        assert stored_file.read() == content


def test_duplicate_save_does_not_overwrite(storage, document_ids):
    storage_key = save_sample(
        storage,
        document_ids,
        b"Original content",
    )

    with pytest.raises(StorageObjectAlreadyExistsError):
        save_sample(
            storage,
            document_ids,
            b"Replacement content",
        )

    with storage.open(storage_key) as stored_file:
        assert stored_file.read() == b"Original content"


def test_delete_document(storage, document_ids):
    storage_key = save_sample(storage, document_ids)

    assert storage.delete(storage_key) is True
    assert storage.exists(storage_key) is False


def test_delete_missing_document_returns_false(storage):
    assert storage.delete("missing/document.txt") is False


def test_storage_key_cannot_escape_root(storage):
    with pytest.raises(ValueError, match="Invalid storage key"):
        storage.open("../outside.txt")


def test_organizations_have_separate_storage_paths(storage):
    document_id = uuid4()
    version_id = uuid4()

    first_key = storage.save(
        organization_id=uuid4(),
        document_id=document_id,
        version_id=version_id,
        file=io.BytesIO(b"Organization one"),
        extension=".txt",
    )

    second_key = storage.save(
        organization_id=uuid4(),
        document_id=document_id,
        version_id=version_id,
        file=io.BytesIO(b"Organization two"),
        extension=".txt",
    )

    assert first_key != second_key

    with storage.open(first_key) as first_file:
        assert first_file.read() == b"Organization one"

    with storage.open(second_key) as second_file:
        assert second_file.read() == b"Organization two"


def test_unsupported_extension_is_rejected(storage, document_ids):
    with pytest.raises(ValueError, match="Unsupported storage file extension"):
        storage.save(
            organization_id=document_ids["organization"],
            document_id=document_ids["document"],
            version_id=document_ids["version"],
            file=io.BytesIO(b"content"),
            extension=".exe",
        )
