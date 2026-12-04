import uuid

from app.ingestion.embeddings import EmbeddingClient
from app.ingestion.vector_store import QdrantVectorStore
from app.retrieval.filters import (
    RetrievalFilters,
    build_qdrant_filter,
    is_version_effective_at,
    parse_iso_datetime,
)
from app.retrieval.schemas import RetrievedChunk


class DenseRetriever:
    """Dense semantic retriever backed by Qdrant with pre-retrieval filters."""

    def __init__(
        self,
        *,
        embedding_client: EmbeddingClient,
        vector_store: QdrantVectorStore,
    ) -> None:
        self.embedding_client = embedding_client
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        *,
        filters: RetrievalFilters,
        top_k: int = 10,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        qdrant_filter = build_qdrant_filter(filters)
        if qdrant_filter is None:
            return []

        query_vector = self.embedding_client.embed_query(query)
        fetch_limit = max(top_k * 3, 20) if filters.as_of is not None else top_k

        points = self.vector_store.search_points(
            query_vector,
            query_filter=qdrant_filter,
            limit=fetch_limit,
            score_threshold=score_threshold,
        )

        results: list[RetrievedChunk] = []
        for point in points:
            payload = point.payload or {}
            if filters.as_of is not None:
                eff_from = parse_iso_datetime(payload.get("effective_from"))
                eff_to = parse_iso_datetime(payload.get("effective_to"))
                if not is_version_effective_at(eff_from, eff_to, filters.as_of):
                    continue

            rank = len(results) + 1
            score = float(point.score)
            results.append(
                RetrievedChunk(
                    chunk_id=uuid.UUID(str(payload.get("chunk_id", point.id))),
                    organization_id=uuid.UUID(str(payload["organization_id"])),
                    document_id=uuid.UUID(str(payload["document_id"])),
                    document_version_id=uuid.UUID(
                        str(payload["document_version_id"])
                    ),
                    version_number=int(payload["version_number"]),
                    chunk_index=int(payload["chunk_index"]),
                    content=str(payload["content"]),
                    content_hash=str(payload["content_hash"]),
                    document_title=str(payload["document_title"]),
                    original_filename=str(payload["original_filename"]),
                    file_type=str(payload["file_type"]),
                    page_start=payload.get("page_start"),
                    page_end=payload.get("page_end"),
                    section_title=payload.get("section_title"),
                    publication_status=str(payload["publication_status"]),
                    score=score,
                    retrieval_source="dense",
                    dense_rank=rank,
                    dense_score=score,
                )
            )
            if len(results) >= top_k:
                break

        return results
