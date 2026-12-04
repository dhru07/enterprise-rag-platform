from collections.abc import Mapping, Sequence
from typing import Any

from app.ingestion.chunking.fixed import FixedSizeChunker
from app.ingestion.chunking.schemas import ChunkingStrategy, DocumentChunk
from app.ingestion.chunking.section import SectionAwareChunker
from app.ingestion.chunking.semantic import EmbeddingFunction, SemanticChunker
from app.ingestion.chunking.tokenizer import TiktokenCounter, TokenCounter
from app.ingestion.schemas import ExtractedPage


class UnsupportedChunkingStrategyError(ValueError):
    """Raised when an unknown chunking strategy is requested."""


def build_chunker(
    strategy: ChunkingStrategy | str = "section_aware",
    *,
    chunk_size_tokens: int = 500,
    chunk_overlap_tokens: int = 50,
    tokenizer: TokenCounter | None = None,
    embed_fn: EmbeddingFunction | None = None,
    min_tokens: int = 50,
    similarity_threshold: float = 0.75,
):
    """Instantiate a configured chunker by strategy name."""
    resolved_tokenizer = tokenizer or TiktokenCounter()

    if strategy == "fixed":
        return FixedSizeChunker(
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            tokenizer=resolved_tokenizer,
        )

    if strategy == "section_aware":
        return SectionAwareChunker(
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            tokenizer=resolved_tokenizer,
        )

    if strategy == "semantic":
        if embed_fn is None:
            raise ValueError(
                "Semantic chunking requires an embed_fn callable."
            )
        return SemanticChunker(
            embed_fn=embed_fn,
            max_tokens=chunk_size_tokens,
            min_tokens=min_tokens,
            similarity_threshold=similarity_threshold,
            tokenizer=resolved_tokenizer,
        )

    raise UnsupportedChunkingStrategyError(
        f"Unsupported chunking strategy: {strategy}"
    )


def chunk_pages(
    pages: Sequence[ExtractedPage],
    *,
    strategy: ChunkingStrategy | str = "section_aware",
    chunk_size_tokens: int = 500,
    chunk_overlap_tokens: int = 50,
    tokenizer: TokenCounter | None = None,
    embed_fn: EmbeddingFunction | None = None,
    base_metadata: Mapping[str, Any] | None = None,
) -> list[DocumentChunk]:
    """Chunk extracted pages using the requested strategy."""
    chunker = build_chunker(
        strategy=strategy,
        chunk_size_tokens=chunk_size_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
        tokenizer=tokenizer,
        embed_fn=embed_fn,
    )
    return chunker.chunk(pages, base_metadata=base_metadata)
