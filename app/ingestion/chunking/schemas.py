import hashlib
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

ChunkingStrategy = Literal["fixed", "section_aware", "semantic"]

_CHUNK_ID_NAMESPACE = uuid.UUID("7f3b8c9e-4d21-4a5b-9e6f-1c2d3e4f5a6b")


def compute_chunk_hash(content: str) -> str:
    """Return a deterministic SHA-256 hash of chunk text."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def build_deterministic_chunk_id(
    document_version_id: uuid.UUID,
    chunk_index: int,
    content_hash: str,
) -> uuid.UUID:
    """Build a deterministic UUID for idempotent vector upserts."""
    seed = f"{document_version_id}:{chunk_index}:{content_hash}"
    return uuid.uuid5(_CHUNK_ID_NAMESPACE, seed)


@dataclass(frozen=True)
class DocumentChunk:
    """A bounded, metadata-rich chunk ready for embedding and citation tracing."""

    chunk_index: int
    content: str
    token_count: int
    char_count: int
    page_start: int | None
    page_end: int | None
    section_title: str | None
    strategy: str
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)
