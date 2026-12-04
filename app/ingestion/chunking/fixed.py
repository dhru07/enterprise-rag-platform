from collections.abc import Mapping, Sequence
from typing import Any

from app.ingestion.chunking.base import (
    TextUnit,
    pack_units_into_chunks,
    validate_chunk_budget,
)
from app.ingestion.chunking.schemas import DocumentChunk
from app.ingestion.chunking.tokenizer import TiktokenCounter, TokenCounter
from app.ingestion.cleaning import clean_pages
from app.ingestion.schemas import ExtractedPage


class FixedSizeChunker:
    """Split documents using a token-budgeted sliding window."""

    strategy = "fixed"

    def __init__(
        self,
        *,
        chunk_size_tokens: int = 500,
        chunk_overlap_tokens: int = 50,
        tokenizer: TokenCounter | None = None,
    ) -> None:
        validate_chunk_budget(chunk_size_tokens, chunk_overlap_tokens)
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.tokenizer = tokenizer or TiktokenCounter()

    def chunk(
        self,
        pages: Sequence[ExtractedPage],
        *,
        base_metadata: Mapping[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        cleaned = clean_pages(pages)
        units: list[TextUnit] = []

        for page in cleaned:
            if not page.text:
                continue

            paragraphs = [
                paragraph.strip()
                for paragraph in page.text.split("\n\n")
                if paragraph.strip()
            ]
            for paragraph in paragraphs:
                units.append(
                    TextUnit(
                        text=paragraph,
                        page_number=page.page_number,
                    )
                )

        return pack_units_into_chunks(
            units,
            tokenizer=self.tokenizer,
            max_tokens=self.chunk_size_tokens,
            overlap_tokens=self.chunk_overlap_tokens,
            strategy=self.strategy,
            base_metadata=base_metadata,
        )
