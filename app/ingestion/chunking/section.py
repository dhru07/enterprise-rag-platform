import re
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

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_BLOCK_RE = re.compile(r"(\[TABLE\].*?\[/TABLE\])", re.DOTALL)


def _split_page_into_blocks(text: str) -> list[str]:
    """Split page text into paragraph/heading blocks while keeping tables intact."""
    blocks: list[str] = []
    for part in _TABLE_BLOCK_RE.split(text):
        stripped = part.strip()
        if not stripped:
            continue
        if stripped.startswith("[TABLE]") and stripped.endswith("[/TABLE]"):
            blocks.append(stripped)
        else:
            for paragraph in stripped.split("\n\n"):
                cleaned = paragraph.strip()
                if cleaned:
                    blocks.append(cleaned)
    return blocks


class SectionAwareChunker:
    """Chunk documents along headings while keeping tables intact when possible."""

    strategy = "section_aware"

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
        current_section: str | None = None

        for page in cleaned:
            if not page.text:
                continue

            for block in _split_page_into_blocks(page.text):
                heading_match = _HEADING_RE.match(block)
                if heading_match:
                    current_section = heading_match.group(2).strip()
                    units.append(
                        TextUnit(
                            text=block,
                            page_number=page.page_number,
                            section_title=current_section,
                        )
                    )
                else:
                    units.append(
                        TextUnit(
                            text=block,
                            page_number=page.page_number,
                            section_title=current_section,
                        )
                    )

        return pack_units_into_chunks(
            units,
            tokenizer=self.tokenizer,
            max_tokens=self.chunk_size_tokens,
            overlap_tokens=self.chunk_overlap_tokens,
            strategy=self.strategy,
            base_metadata=base_metadata,
            group_by_section=True,
        )
