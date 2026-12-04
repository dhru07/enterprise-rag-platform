from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from app.ingestion.chunking.schemas import DocumentChunk, compute_chunk_hash
from app.ingestion.chunking.tokenizer import TokenCounter
from app.ingestion.schemas import ExtractedPage


class Chunker(Protocol):
    """Protocol implemented by all document chunking strategies."""

    def chunk(
        self,
        pages: Sequence[ExtractedPage],
        *,
        base_metadata: Mapping[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        """Split extracted pages into ordered DocumentChunk instances."""
        ...


@dataclass(frozen=True)
class TextUnit:
    """Atomic text block associated with a page and optional section title."""

    text: str
    page_number: int | None
    section_title: str | None = None


def validate_chunk_budget(
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
) -> None:
    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens must be greater than zero.")
    if chunk_overlap_tokens < 0:
        raise ValueError("chunk_overlap_tokens cannot be negative.")
    if chunk_overlap_tokens >= chunk_size_tokens:
        raise ValueError(
            "chunk_overlap_tokens must be smaller than chunk_size_tokens."
        )


def create_document_chunk(
    *,
    chunk_index: int,
    content: str,
    tokenizer: TokenCounter,
    page_start: int | None,
    page_end: int | None,
    section_title: str | None,
    strategy: str,
    base_metadata: Mapping[str, Any] | None = None,
) -> DocumentChunk:
    """Construct a DocumentChunk with token count, hash, and copied metadata."""
    cleaned_content = content.strip()
    metadata = dict(base_metadata) if base_metadata else {}

    return DocumentChunk(
        chunk_index=chunk_index,
        content=cleaned_content,
        token_count=tokenizer.count_tokens(cleaned_content),
        char_count=len(cleaned_content),
        page_start=page_start,
        page_end=page_end,
        section_title=section_title,
        strategy=strategy,
        content_hash=compute_chunk_hash(cleaned_content),
        metadata=metadata,
    )


def pack_units_into_chunks(
    units: Sequence[TextUnit],
    *,
    tokenizer: TokenCounter,
    max_tokens: int,
    overlap_tokens: int,
    strategy: str,
    base_metadata: Mapping[str, Any] | None = None,
    separator: str = "\n\n",
    group_by_section: bool = False,
) -> list[DocumentChunk]:
    """Pack TextUnits into token-bounded chunks with optional overlap.

    Oversized single units are split via tokenizer.split_windows so no chunk
    exceeds max_tokens.
    """
    validate_chunk_budget(max_tokens, overlap_tokens)

    chunks: list[DocumentChunk] = []
    buffer: list[TextUnit] = []
    current_section: str | None = None

    def flush_buffer() -> None:
        if not buffer:
            return
        text = separator.join(unit.text for unit in buffer).strip()
        if not text:
            buffer.clear()
            return
        page_numbers = [
            unit.page_number for unit in buffer if unit.page_number is not None
        ]
        chunks.append(
            create_document_chunk(
                chunk_index=len(chunks),
                content=text,
                tokenizer=tokenizer,
                page_start=min(page_numbers) if page_numbers else None,
                page_end=max(page_numbers) if page_numbers else None,
                section_title=current_section,
                strategy=strategy,
                base_metadata=base_metadata,
            )
        )

    def seed_overlap(source_units: list[TextUnit]) -> list[TextUnit]:
        if overlap_tokens <= 0 or not source_units:
            return []
        retained: list[TextUnit] = []
        for unit in reversed(source_units):
            candidate = [unit, *retained]
            candidate_text = separator.join(item.text for item in candidate)
            if tokenizer.count_tokens(candidate_text) <= overlap_tokens:
                retained = candidate
            else:
                break
        if retained:
            return retained

        last_unit = source_units[-1]
        if last_unit.text.startswith("[TABLE]"):
            return []

        tail = tokenizer.tail_tokens(last_unit.text, overlap_tokens)
        if not tail:
            return []
        return [
            TextUnit(
                text=tail,
                page_number=last_unit.page_number,
                section_title=last_unit.section_title,
            )
        ]

    for unit in units:
        unit_text = unit.text.strip()
        if not unit_text:
            continue

        if group_by_section and buffer and unit.section_title != current_section:
            flush_buffer()
            buffer.clear()

        current_section = unit.section_title

        if tokenizer.count_tokens(unit_text) > max_tokens:
            if buffer:
                flush_buffer()
                buffer.clear()

            windows = tokenizer.split_windows(
                unit_text,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
            )
            for window in windows:
                chunks.append(
                    create_document_chunk(
                        chunk_index=len(chunks),
                        content=window,
                        tokenizer=tokenizer,
                        page_start=unit.page_number,
                        page_end=unit.page_number,
                        section_title=unit.section_title,
                        strategy=strategy,
                        base_metadata=base_metadata,
                    )
                )
            continue

        candidate_units = [*buffer, TextUnit(unit_text, unit.page_number, unit.section_title)]
        candidate_text = separator.join(item.text for item in candidate_units)

        if buffer and tokenizer.count_tokens(candidate_text) > max_tokens:
            flush_buffer()
            overlap_units = seed_overlap(buffer)
            buffer = [*overlap_units, TextUnit(unit_text, unit.page_number, unit.section_title)]

            # Ensure overlap + new unit never exceeds max_tokens.
            while len(buffer) > 1 and (
                tokenizer.count_tokens(separator.join(item.text for item in buffer))
                > max_tokens
            ):
                buffer.pop(0)
        else:
            buffer = candidate_units

    if buffer:
        flush_buffer()

    return chunks
