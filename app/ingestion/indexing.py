import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.models.document import Document
from app.database.models.document_chunk import DocumentChunkRecord
from app.database.models.document_extraction import DocumentExtraction
from app.database.models.document_version import DocumentVersion
from app.ingestion.chunking import (
    ChunkingStrategy,
    TiktokenCounter,
    TokenCounter,
    build_deterministic_chunk_id,
    chunk_pages,
)
from app.ingestion.embeddings import EmbeddingClient
from app.ingestion.schemas import ExtractedPage
from app.ingestion.vector_store import VectorChunkPoint, VectorStore

logger = logging.getLogger(__name__)


class IndexingError(Exception):
    """Base exception for chunking and vector indexing failures."""


class MissingExtractionError(IndexingError):
    """Raised when attempting to index a version with no DocumentExtraction."""


@dataclass(frozen=True)
class IndexingResult:
    """Outcome of chunking, embedding, and indexing a document version."""

    document_version_id: uuid.UUID
    chunks: list[DocumentChunkRecord]
    points_upserted: int


def _now() -> datetime:
    return datetime.now(UTC)


def index_document_version(
    session: Session,
    *,
    version_id: uuid.UUID,
    embedding_client: EmbeddingClient,
    vector_store: VectorStore,
    organization_id: uuid.UUID | None = None,
    strategy: ChunkingStrategy | str | None = None,
    chunk_size_tokens: int | None = None,
    chunk_overlap_tokens: int | None = None,
    tokenizer: TokenCounter | None = None,
) -> IndexingResult:
    """Chunk a version's extraction, persist chunks in PG, and upsert to Qdrant.

    The caller must pass a session with no active transaction.
    """
    settings = get_settings()
    resolved_strategy = strategy or settings.chunking_strategy
    resolved_chunk_size = (
        chunk_size_tokens
        if chunk_size_tokens is not None
        else settings.chunk_size_tokens
    )
    resolved_overlap = (
        chunk_overlap_tokens
        if chunk_overlap_tokens is not None
        else settings.chunk_overlap_tokens
    )
    resolved_tokenizer = tokenizer or TiktokenCounter(
        model=embedding_client.model_name
    )

    if vector_store.dimensions != embedding_client.dimensions:
        raise IndexingError(
            f"Vector store dimensions ({vector_store.dimensions}) do not match "
            f"embedding client dimensions ({embedding_client.dimensions})."
        )

    with session.begin():
        version = session.scalar(
            select(DocumentVersion).where(DocumentVersion.id == version_id)
        )
        if version is None:
            raise IndexingError(f"Document version {version_id} does not exist.")

        document = session.scalar(
            select(Document).where(Document.id == version.document_id)
        )
        if document is None or (
            organization_id is not None
            and document.organization_id != organization_id
        ):
            raise IndexingError(f"Document version {version_id} does not exist.")

        extraction = session.scalar(
            select(DocumentExtraction).where(
                DocumentExtraction.document_version_id == version_id
            )
        )
        if extraction is None:
            raise MissingExtractionError(
                f"Document version {version_id} has no extraction record."
            )

        doc_org_id = document.organization_id
        document_id = document.id
        document_title = document.title
        document_status = document.status
        version_number = version.version_number
        publication_status = version.publication_status
        effective_from = (
            version.effective_from.isoformat()
            if version.effective_from is not None
            else None
        )
        effective_to = (
            version.effective_to.isoformat()
            if version.effective_to is not None
            else None
        )
        original_filename = version.original_filename
        file_type = extraction.file_type
        raw_pages = list(extraction.pages)

    pages = [
        ExtractedPage(
            page_number=int(item["page_number"]),
            text=str(item.get("text", "")),
        )
        for item in raw_pages
    ]

    embed_fn = (
        embedding_client.embed_documents
        if resolved_strategy == "semantic"
        else None
    )

    base_metadata = {
        "organization_id": str(doc_org_id),
        "document_id": str(document_id),
        "document_version_id": str(version_id),
        "version_number": version_number,
        "document_title": document_title,
        "original_filename": original_filename,
        "file_type": file_type,
    }

    chunks = chunk_pages(
        pages,
        strategy=resolved_strategy,
        chunk_size_tokens=resolved_chunk_size,
        chunk_overlap_tokens=resolved_overlap,
        tokenizer=resolved_tokenizer,
        embed_fn=embed_fn,
        base_metadata=base_metadata,
    )

    if not chunks:
        with session.begin():
            session.execute(
                delete(DocumentChunkRecord).where(
                    DocumentChunkRecord.document_version_id == version_id
                )
            )
        vector_store.delete_version_chunks(
            version_id,
            organization_id=doc_org_id,
        )
        logger.info(
            "No indexable chunks produced for document version.",
            extra={
                "organization_id": str(doc_org_id),
                "document_id": str(document_id),
                "version_id": str(version_id),
            },
        )
        return IndexingResult(
            document_version_id=version_id,
            chunks=[],
            points_upserted=0,
        )

    chunk_ids = [
        build_deterministic_chunk_id(
            version_id,
            chunk.chunk_index,
            chunk.content_hash,
        )
        for chunk in chunks
    ]

    vectors = embedding_client.embed_documents(
        [chunk.content for chunk in chunks],
        title=document_title,
    )
    if len(vectors) != len(chunks):
        raise IndexingError(
            f"Expected {len(chunks)} embedding vectors, got {len(vectors)}."
        )

    # Persist chunk metadata in PostgreSQL first with qdrant_synced_at=None.
    records: list[DocumentChunkRecord] = []
    with session.begin():
        session.execute(
            delete(DocumentChunkRecord).where(
                DocumentChunkRecord.document_version_id == version_id
            )
        )
        for chunk_id, chunk in zip(chunk_ids, chunks, strict=True):
            record = DocumentChunkRecord(
                id=chunk_id,
                document_version_id=version_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                content_hash=chunk.content_hash,
                token_count=chunk.token_count,
                char_count=chunk.char_count,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                section_title=chunk.section_title,
                strategy=chunk.strategy,
                embedding_model=embedding_client.model_name,
                embedding_dimensions=embedding_client.dimensions,
                qdrant_synced_at=None,
                chunk_metadata=dict(chunk.metadata),
            )
            session.add(record)
            records.append(record)
        session.flush()

    points = [
        VectorChunkPoint(
            id=chunk_id,
            vector=vector,
            payload={
                "organization_id": str(doc_org_id),
                "document_id": str(document_id),
                "document_version_id": str(version_id),
                "version_number": version_number,
                "document_status": document_status,
                "publication_status": publication_status,
                "effective_from": effective_from,
                "effective_to": effective_to,
                "document_title": document_title,
                "original_filename": original_filename,
                "file_type": file_type,
                "chunk_id": str(chunk_id),
                "chunk_index": chunk.chunk_index,
                "content_hash": chunk.content_hash,
                "content": chunk.content,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "section_title": chunk.section_title,
                "strategy": chunk.strategy,
                "token_count": chunk.token_count,
            },
        )
        for chunk_id, chunk, vector in zip(
            chunk_ids,
            chunks,
            vectors,
            strict=True,
        )
    ]

    # Replace any prior vectors for this version, then mark synced in PostgreSQL.
    vector_store.delete_version_chunks(
        version_id,
        organization_id=doc_org_id,
    )
    points_upserted = vector_store.upsert_version_chunks(points)

    synced_at = _now()
    with session.begin():
        records = list(
            session.scalars(
                select(DocumentChunkRecord)
                .where(DocumentChunkRecord.document_version_id == version_id)
                .order_by(DocumentChunkRecord.chunk_index)
            ).all()
        )
        for record in records:
            record.qdrant_synced_at = synced_at
        session.flush()

    logger.info(
        "Indexed document version chunks in PostgreSQL and Qdrant.",
        extra={
            "organization_id": str(doc_org_id),
            "document_id": str(document_id),
            "version_id": str(version_id),
            "chunk_count": len(records),
            "points_upserted": points_upserted,
        },
    )

    return IndexingResult(
        document_version_id=version_id,
        chunks=records,
        points_upserted=points_upserted,
    )
