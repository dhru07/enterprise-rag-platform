import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from qdrant_client import QdrantClient, models


class VectorStoreError(Exception):
    """Base exception for vector database operations."""


class VectorStoreConfigurationError(VectorStoreError):
    """Raised when an existing collection's vector config does not match."""


@dataclass(frozen=True)
class VectorChunkPoint:
    """A vector point paired with tenant/version/citation payload."""

    id: uuid.UUID
    vector: list[float]
    payload: dict[str, Any]


class VectorStore(Protocol):
    """Protocol for vector storage backends used during indexing."""

    collection_name: str
    dimensions: int

    def ensure_collection(self) -> None:
        """Create collection and payload indexes if missing."""
        ...

    def upsert_version_chunks(
        self,
        points: Sequence[VectorChunkPoint],
        *,
        batch_size: int = 64,
    ) -> int:
        """Upsert chunk vectors into the store and return count upserted."""
        ...

    def delete_version_chunks(
        self,
        document_version_id: uuid.UUID,
        *,
        organization_id: uuid.UUID,
    ) -> None:
        """Delete all vectors belonging to a tenant's document version."""
        ...

    def set_version_payload(
        self,
        document_version_id: uuid.UUID,
        *,
        organization_id: uuid.UUID,
        payload: dict[str, Any],
    ) -> None:
        """Update metadata payload fields for all chunks of a document version."""
        ...


_INDEXED_KEYWORD_FIELDS = (
    "organization_id",
    "document_id",
    "document_version_id",
    "publication_status",
    "document_status",
    "file_type",
    "section_title",
)


class QdrantVectorStore:
    """Qdrant vector store with tenant-scoped operations and payload indexes."""

    def __init__(
        self,
        *,
        url: str = "http://localhost:6333",
        collection_name: str = "document_chunks",
        dimensions: int = 1536,
        client: QdrantClient | None = None,
    ) -> None:
        if dimensions <= 0:
            raise VectorStoreConfigurationError(
                "dimensions must be greater than zero."
            )

        self.url = url
        self.collection_name = collection_name
        self.dimensions = dimensions
        self._client = client

    def _get_client(self) -> QdrantClient:
        if self._client is None:
            self._client = QdrantClient(url=self.url)
        return self._client

    def ensure_collection(self) -> None:
        client = self._get_client()

        if not client.collection_exists(self.collection_name):
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.dimensions,
                    distance=models.Distance.COSINE,
                ),
            )
        else:
            info = client.get_collection(self.collection_name)
            vectors_cfg = info.config.params.vectors
            existing_size = getattr(vectors_cfg, "size", None)
            if existing_size is not None and existing_size != self.dimensions:
                raise VectorStoreConfigurationError(
                    f"Qdrant collection '{self.collection_name}' has dimension "
                    f"{existing_size}, expected {self.dimensions}."
                )

        for field_name in _INDEXED_KEYWORD_FIELDS:
            client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )

    @staticmethod
    def _version_filter(
        *,
        organization_id: uuid.UUID,
        document_version_id: uuid.UUID,
    ) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="organization_id",
                    match=models.MatchValue(value=str(organization_id)),
                ),
                models.FieldCondition(
                    key="document_version_id",
                    match=models.MatchValue(value=str(document_version_id)),
                ),
            ]
        )

    def upsert_version_chunks(
        self,
        points: Sequence[VectorChunkPoint],
        *,
        batch_size: int = 64,
    ) -> int:
        if not points:
            return 0

        self.ensure_collection()
        client = self._get_client()

        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            qdrant_points = [
                models.PointStruct(
                    id=str(point.id),
                    vector=list(point.vector),
                    payload=dict(point.payload),
                )
                for point in batch
            ]
            client.upsert(
                collection_name=self.collection_name,
                points=qdrant_points,
                wait=True,
            )

        return len(points)

    def delete_version_chunks(
        self,
        document_version_id: uuid.UUID,
        *,
        organization_id: uuid.UUID,
    ) -> None:
        client = self._get_client()
        if not client.collection_exists(self.collection_name):
            return

        client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=self._version_filter(
                    organization_id=organization_id,
                    document_version_id=document_version_id,
                )
            ),
            wait=True,
        )

    def count_version_chunks(
        self,
        document_version_id: uuid.UUID,
        *,
        organization_id: uuid.UUID,
    ) -> int:
        client = self._get_client()
        if not client.collection_exists(self.collection_name):
            return 0

        result = client.count(
            collection_name=self.collection_name,
            count_filter=self._version_filter(
                organization_id=organization_id,
                document_version_id=document_version_id,
            ),
            exact=True,
        )
        return result.count

    def set_version_payload(
        self,
        document_version_id: uuid.UUID,
        *,
        organization_id: uuid.UUID,
        payload: dict[str, Any],
    ) -> None:
        """Update metadata payload fields for all chunks of a document version."""
        client = self._get_client()
        if not client.collection_exists(self.collection_name):
            return

        client.set_payload(
            collection_name=self.collection_name,
            payload=payload,
            points=models.FilterSelector(
                filter=self._version_filter(
                    organization_id=organization_id,
                    document_version_id=document_version_id,
                )
            ),
            wait=True,
        )

    def search_points(
        self,
        query_vector: Sequence[float],
        *,
        query_filter: models.Filter,
        limit: int = 10,
        score_threshold: float | None = None,
    ) -> list[models.ScoredPoint]:
        """Run a filtered dense vector similarity search in Qdrant."""
        client = self._get_client()
        if not client.collection_exists(self.collection_name):
            return []

        response = client.query_points(
            collection_name=self.collection_name,
            query=list(query_vector),
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
            score_threshold=score_threshold,
        )
        return list(response.points)
