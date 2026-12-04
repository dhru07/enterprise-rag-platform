import io
import uuid

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import select

from app.core.config import get_settings
from app.database.models.document_chunk import DocumentChunkRecord
from app.ingestion.chunking import WhitespaceTokenCounter
from app.ingestion.embeddings import l2_normalize
from app.ingestion.indexing import index_document_version
from app.ingestion.pipeline import ingest_document, process_ingestion_job
from app.ingestion.storage_backends.local import LocalStorageBackend
from app.ingestion.vector_store import (
    QdrantVectorStore,
    VectorStoreConfigurationError,
)


class _DeterministicEmbeddingClient:
    model_name = "fake-gemini-embedding"
    dimensions = 8

    def embed_documents(self, texts, *, title=None):
        vectors = []
        for idx, text in enumerate(texts):
            raw = [float((len(text) + idx + d) % 7 + 1) for d in range(self.dimensions)]
            vectors.append(l2_normalize(raw))
        return vectors

    def embed_query(self, text):
        raw = [float((len(text) + d) % 7 + 1) for d in range(self.dimensions)]
        return l2_normalize(raw)


@pytest.fixture
def qdrant_store():
    settings = get_settings()
    collection_name = f"test_chunks_{uuid.uuid4().hex}"
    raw_client = QdrantClient(url=settings.qdrant_url)
    store = QdrantVectorStore(
        url=settings.qdrant_url,
        collection_name=collection_name,
        dimensions=8,
        client=raw_client,
    )
    yield store
    if raw_client.collection_exists(collection_name):
        raw_client.delete_collection(collection_name)


@pytest.fixture
def local_storage(tmp_path) -> LocalStorageBackend:
    return LocalStorageBackend(root=tmp_path / "storage")


def test_ingest_and_index_end_to_end_with_qdrant(
    db_session, sample_document, local_storage, qdrant_store
):
    content = (
        b"## Security Policy\n\n"
        b"All enterprise documents are tenant-isolated by organization.\n\n"
        b"## Retention Policy\n\n"
        b"Document versions remain immutable for audit traceability."
    )
    embedding_client = _DeterministicEmbeddingClient()

    result = ingest_document(
        db_session,
        storage=local_storage,
        organization_id=sample_document["organization_id"],
        document_id=sample_document["document_id"],
        uploaded_by=sample_document["user_id"],
        filename="policy.txt",
        file=io.BytesIO(content),
        embedding_client=embedding_client,
        vector_store=qdrant_store,
        chunking_strategy="section_aware",
        chunk_size_tokens=20,
        chunk_overlap_tokens=3,
        tokenizer=WhitespaceTokenCounter(),
    )

    assert result.version.processing_status == "completed"
    assert result.job.status == "completed"

    chunks = db_session.scalars(
        select(DocumentChunkRecord)
        .where(DocumentChunkRecord.document_version_id == result.version.id)
        .order_by(DocumentChunkRecord.chunk_index)
    ).all()

    assert len(chunks) == 2
    assert chunks[0].section_title == "Security Policy"
    assert chunks[1].section_title == "Retention Policy"
    assert all(chunk.embedding_model == "fake-gemini-embedding" for chunk in chunks)
    assert all(chunk.embedding_dimensions == 8 for chunk in chunks)
    assert all(chunk.qdrant_synced_at is not None for chunk in chunks)

    qdrant_count = qdrant_store.count_version_chunks(
        result.version.id,
        organization_id=sample_document["organization_id"],
    )
    assert qdrant_count == 2


def test_reindex_replaces_old_chunks_without_stale_vectors(
    db_session, sample_document, local_storage, qdrant_store
):
    text = " ".join(f"word{i}" for i in range(30)).encode("utf-8")
    embedding_client = _DeterministicEmbeddingClient()

    result = ingest_document(
        db_session,
        storage=local_storage,
        organization_id=sample_document["organization_id"],
        document_id=sample_document["document_id"],
        uploaded_by=sample_document["user_id"],
        filename="long.txt",
        file=io.BytesIO(text),
        embedding_client=embedding_client,
        vector_store=qdrant_store,
        chunking_strategy="fixed",
        chunk_size_tokens=10,
        chunk_overlap_tokens=2,
        tokenizer=WhitespaceTokenCounter(),
    )

    initial_count = qdrant_store.count_version_chunks(
        result.version.id,
        organization_id=sample_document["organization_id"],
    )
    assert initial_count >= 3

    reindexed = index_document_version(
        db_session,
        version_id=result.version.id,
        embedding_client=embedding_client,
        vector_store=qdrant_store,
        organization_id=sample_document["organization_id"],
        strategy="fixed",
        chunk_size_tokens=30,
        chunk_overlap_tokens=0,
        tokenizer=WhitespaceTokenCounter(),
    )

    assert len(reindexed.chunks) == 1
    assert reindexed.points_upserted == 1
    assert (
        qdrant_store.count_version_chunks(
            result.version.id,
            organization_id=sample_document["organization_id"],
        )
        == 1
    )


def test_qdrant_failure_leaves_unsynced_pg_chunks_and_job_retryable(
    db_session, sample_document, local_storage, qdrant_store, monkeypatch
):
    embedding_client = _DeterministicEmbeddingClient()
    original_upsert = qdrant_store.upsert_version_chunks

    def fail_upsert(*args, **kwargs):
        raise ConnectionError("Qdrant unavailable")

    monkeypatch.setattr(qdrant_store, "upsert_version_chunks", fail_upsert)

    with pytest.raises(ConnectionError, match="Qdrant unavailable"):
        ingest_document(
            db_session,
            storage=local_storage,
            organization_id=sample_document["organization_id"],
            document_id=sample_document["document_id"],
            uploaded_by=sample_document["user_id"],
            filename="qdrant-fail.txt",
            file=io.BytesIO(b"Important policy content for retry test."),
            embedding_client=embedding_client,
            vector_store=qdrant_store,
            tokenizer=WhitespaceTokenCounter(),
        )

    from app.database.models.document_version import DocumentVersion
    from app.database.models.ingestion_job import IngestionJob

    version = db_session.scalar(
        select(DocumentVersion).where(
            DocumentVersion.document_id == sample_document["document_id"]
        )
    )
    job = db_session.scalar(
        select(IngestionJob).where(
            IngestionJob.document_version_id == version.id
        )
    )
    chunks = db_session.scalars(
        select(DocumentChunkRecord).where(
            DocumentChunkRecord.document_version_id == version.id
        )
    ).all()

    assert version.processing_status == "failed"
    assert job.status == "failed"
    assert "Qdrant unavailable" in (job.error_message or "")
    assert len(chunks) == 1
    assert chunks[0].qdrant_synced_at is None
    db_session.commit()

    # Restore Qdrant upsert and retry the failed job.
    monkeypatch.setattr(qdrant_store, "upsert_version_chunks", original_upsert)

    result = process_ingestion_job(
        db_session,
        storage=local_storage,
        job_id=job.id,
        organization_id=sample_document["organization_id"],
        embedding_client=embedding_client,
        vector_store=qdrant_store,
        tokenizer=WhitespaceTokenCounter(),
    )

    assert result.version.processing_status == "completed"
    assert result.job.status == "completed"
    assert result.job.attempts == 2

    refreshed_chunks = db_session.scalars(
        select(DocumentChunkRecord).where(
            DocumentChunkRecord.document_version_id == version.id
        )
    ).all()
    assert len(refreshed_chunks) == 1
    assert refreshed_chunks[0].qdrant_synced_at is not None
    assert (
        qdrant_store.count_version_chunks(
            version.id,
            organization_id=sample_document["organization_id"],
        )
        == 1
    )


def test_qdrant_dimension_mismatch_raises_configuration_error(qdrant_store):
    qdrant_store.ensure_collection()
    mismatched_store = QdrantVectorStore(
        url=qdrant_store.url,
        collection_name=qdrant_store.collection_name,
        dimensions=1536,
        client=qdrant_store._get_client(),
    )

    with pytest.raises(
        VectorStoreConfigurationError,
        match="has dimension 8, expected 1536",
    ):
        mismatched_store.ensure_collection()
