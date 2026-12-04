import uuid
from dataclasses import dataclass
from typing import Literal

RetrievalSource = Literal["dense", "sparse", "hybrid"]


@dataclass(frozen=True)
class RetrievedChunk:
    """Authorized retrieved chunk with provenance for ranking and citations."""

    chunk_id: uuid.UUID
    organization_id: uuid.UUID
    document_id: uuid.UUID
    document_version_id: uuid.UUID
    version_number: int
    chunk_index: int
    content: str
    content_hash: str
    document_title: str
    original_filename: str
    file_type: str
    page_start: int | None
    page_end: int | None
    section_title: str | None
    publication_status: str
    score: float
    retrieval_source: RetrievalSource
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float | None = None
    sparse_score: float | None = None
