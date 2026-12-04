import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from app.ingestion.chunking.base import (
    TextUnit,
    create_document_chunk,
    validate_chunk_budget,
)
from app.ingestion.chunking.schemas import DocumentChunk
from app.ingestion.chunking.tokenizer import TiktokenCounter, TokenCounter
from app.ingestion.cleaning import clean_pages
from app.ingestion.schemas import ExtractedPage

EmbeddingFunction = Callable[[Sequence[str]], list[list[float]]]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0

    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / (norm_a * norm_b)


def _split_into_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for paragraph in text.split("\n\n"):
        cleaned = paragraph.strip()
        if not cleaned:
            continue
        if cleaned.startswith("[TABLE]") and cleaned.endswith("[/TABLE]"):
            sentences.append(cleaned)
            continue
        for part in _SENTENCE_SPLIT_RE.split(cleaned):
            sentence = part.strip()
            if sentence:
                sentences.append(sentence)
    return sentences


class SemanticChunker:
    """Group adjacent sentences by embedding similarity within token bounds."""

    strategy = "semantic"

    def __init__(
        self,
        *,
        embed_fn: EmbeddingFunction,
        max_tokens: int = 500,
        min_tokens: int = 50,
        similarity_threshold: float = 0.75,
        tokenizer: TokenCounter | None = None,
    ) -> None:
        validate_chunk_budget(max_tokens, 0)
        if min_tokens < 0 or min_tokens > max_tokens:
            raise ValueError(
                "min_tokens must be between 0 and max_tokens inclusive."
            )
        if not -1.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between -1.0 and 1.0.")

        self.embed_fn = embed_fn
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens
        self.similarity_threshold = similarity_threshold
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
            for sentence in _split_into_sentences(page.text):
                if self.tokenizer.count_tokens(sentence) > self.max_tokens:
                    for window in self.tokenizer.split_windows(
                        sentence,
                        max_tokens=self.max_tokens,
                        overlap_tokens=0,
                    ):
                        units.append(TextUnit(text=window, page_number=page.page_number))
                else:
                    units.append(TextUnit(text=sentence, page_number=page.page_number))

        if not units:
            return []

        embeddings = self.embed_fn([unit.text for unit in units])
        if len(embeddings) != len(units):
            raise ValueError(
                "Embedding function returned a mismatched number of vectors."
            )

        chunks: list[DocumentChunk] = []
        buffer: list[TextUnit] = [units[0]]

        def flush() -> None:
            text = " ".join(item.text for item in buffer).strip()
            if not text:
                return
            page_numbers = [
                item.page_number for item in buffer if item.page_number is not None
            ]
            chunks.append(
                create_document_chunk(
                    chunk_index=len(chunks),
                    content=text,
                    tokenizer=self.tokenizer,
                    page_start=min(page_numbers) if page_numbers else None,
                    page_end=max(page_numbers) if page_numbers else None,
                    section_title=None,
                    strategy=self.strategy,
                    base_metadata=base_metadata,
                )
            )

        for idx in range(1, len(units)):
            next_unit = units[idx]
            current_text = " ".join(item.text for item in buffer)
            candidate_text = f"{current_text} {next_unit.text}".strip()

            current_tokens = self.tokenizer.count_tokens(current_text)
            candidate_tokens = self.tokenizer.count_tokens(candidate_text)
            similarity = _cosine_similarity(embeddings[idx - 1], embeddings[idx])

            should_split = (
                candidate_tokens > self.max_tokens
                or (
                    current_tokens >= self.min_tokens
                    and similarity < self.similarity_threshold
                )
            )

            if should_split:
                flush()
                buffer = [next_unit]
            else:
                buffer.append(next_unit)

        if buffer:
            flush()

        return chunks
