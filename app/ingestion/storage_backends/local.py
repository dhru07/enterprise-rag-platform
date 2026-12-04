
import os
import tempfile
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

from app.ingestion.storage import StorageBackend

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
CHUNK_SIZE = 1024 * 1024


class StorageObjectAlreadyExistsError(Exception):
    """Raised when attempting to overwrite an existing stored document."""


class LocalStorageBackend(StorageBackend):
    """Filesystem-backed document storage."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _build_storage_key(
        self,
        organization_id: UUID,
        document_id: UUID,
        version_id: UUID,
        extension: str,
    ) -> str:
        normalized_extension = extension.lower()

        if normalized_extension not in ALLOWED_EXTENSIONS:
            raise ValueError("Unsupported storage file extension.")

        return (
            Path("organizations")
            / str(organization_id)
            / "documents"
            / str(document_id)
            / "versions"
            / str(version_id)
            / f"original{normalized_extension}"
        ).as_posix()

    def _resolve_key(self, storage_key: str) -> Path:
        relative_path = Path(storage_key)

        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError("Invalid storage key.")

        resolved_path = (self.root / relative_path).resolve()

        if not resolved_path.is_relative_to(self.root):
            raise ValueError("Storage key escapes the storage root.")

        return resolved_path

    def save(
        self,
        organization_id: UUID,
        document_id: UUID,
        version_id: UUID,
        file: BinaryIO,
        extension: str,
    ) -> str:
        storage_key = self._build_storage_key(
            organization_id,
            document_id,
            version_id,
            extension,
        )

        destination = self._resolve_key(storage_key)
        destination.parent.mkdir(parents=True, exist_ok=True)

        # Recheck after directory creation to detect unsafe path changes.
        destination = self._resolve_key(storage_key)

        temporary_path: Path | None = None

        try:
            file.seek(0)

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=destination.parent,
                prefix=".upload-",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

                while chunk := file.read(CHUNK_SIZE):
                    temporary_file.write(chunk)

                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            # Atomic creation without replacing an existing destination.
            os.link(temporary_path, destination)

            return storage_key

        except FileExistsError as exc:
            raise StorageObjectAlreadyExistsError(
                "A file already exists for this document version."
            ) from exc

        finally:
            file.seek(0)

            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def open(self, storage_key: str) -> BinaryIO:
        path = self._resolve_key(storage_key)
        return path.open("rb")

    def exists(self, storage_key: str) -> bool:
        path = self._resolve_key(storage_key)
        return path.is_file()

    def delete(self, storage_key: str) -> bool:
        path = self._resolve_key(storage_key)

        if not path.exists():
            return False

        if not path.is_file():
            raise ValueError("Storage object is not a regular file.")

        path.unlink()
        return True
