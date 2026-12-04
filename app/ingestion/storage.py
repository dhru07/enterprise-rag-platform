
from abc import ABC, abstractmethod
from typing import BinaryIO
from uuid import UUID


class StorageBackend(ABC):
    """Interface for storing original uploaded documents."""

    @abstractmethod
    def save(
        self,
        organization_id: UUID,
        document_id: UUID,
        version_id: UUID,
        file: BinaryIO,
        extension: str,
    ) -> str:
        """Store a document and return its storage key."""
        raise NotImplementedError

    @abstractmethod
    def open(self, storage_key: str) -> BinaryIO:
        """Open a stored document for reading."""
        raise NotImplementedError

    @abstractmethod
    def delete(self, storage_key: str) -> bool:
        """Delete a stored document. Return False if it does not exist."""
        raise NotImplementedError

    @abstractmethod
    def exists(self, storage_key: str) -> bool:
        """Check whether a stored document exists."""
        raise NotImplementedError
