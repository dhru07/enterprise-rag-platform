import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from app.ingestion.chunking.tokenizer import TiktokenCounter, TokenCounter
from app.retrieval.reranker import RerankedChunk
from app.retrieval.schemas import RetrievedChunk

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class ContextCitation:
    """Traceable source reference bound to a numbered [n] block in context."""

    citation_index: int
    organization_id: uuid.UUID
    document_id: uuid.UUID
    document_version_id: uuid.UUID
    version_number: int
    chunk_id: uuid.UUID
    chunk_index: int
    content_hash: str
    document_title: str
    original_filename: str
    file_type: str
    page_start: int | None
    page_end: int | None
    section_title: str | None
    publication_status: str
    relevance_score: float
    excerpt: str


@dataclass(frozen=True)
class AssembledContext:
    """Token-bounded context and citation map produced after relevance gating."""

    should_answer: bool
    refusal_reason: str | None
    context_text: str
    citations: list[ContextCitation]
    total_tokens: int
    dropped_duplicates: int
    dropped_low_relevance: int
    dropped_per_doc_cap: int
    dropped_token_budget: int


def _token_jaccard(text_a: str, text_b: str) -> float:
    tokens_a = set(_WORD_RE.findall(text_a.lower()))
    tokens_b = set(_WORD_RE.findall(text_b.lower()))
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    return len(tokens_a & tokens_b) / len(union)


def _format_page_label(page_start: int | None, page_end: int | None) -> str:
    if page_start is None:
        return "N/A"
    if page_end is None or page_end == page_start:
        return str(page_start)
    return f"{page_start}-{page_end}"


def _format_evidence_block(
    citation_index: int,
    chunk: RetrievedChunk,
    content: str,
) -> str:
    pages = _format_page_label(chunk.page_start, chunk.page_end)
    section = chunk.section_title or "General"
    header = (
        f"[{citation_index}] Document: {chunk.document_title} "
        f"(file: {chunk.original_filename}, v{chunk.version_number}, "
        f"pages: {pages}, section: {section}, chunk_id: {chunk.chunk_id})"
    )
    return f"{header}\n{content}"


class ContextBuilder:
    """Deduplicate, relevance-gate, and pack evidence within a token budget."""

    def __init__(
        self,
        *,
        max_context_tokens: int = 3000,
        min_top_score: float = 0.15,
        min_chunk_score: float = 0.05,
        max_overlap_ratio: float = 0.75,
        max_chunks_per_document: int | None = 3,
        tokenizer: TokenCounter | None = None,
    ) -> None:
        if max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be greater than zero.")
        if min_top_score < 0.0 or min_chunk_score < 0.0:
            raise ValueError("Relevance thresholds cannot be negative.")
        if not 0.0 < max_overlap_ratio <= 1.0:
            raise ValueError("max_overlap_ratio must be in (0.0, 1.0].")
        if max_chunks_per_document is not None and max_chunks_per_document <= 0:
            raise ValueError("max_chunks_per_document must be positive.")

        self.max_context_tokens = max_context_tokens
        self.min_top_score = min_top_score
        self.min_chunk_score = min_chunk_score
        self.max_overlap_ratio = max_overlap_ratio
        self.max_chunks_per_document = max_chunks_per_document
        self.tokenizer = tokenizer or TiktokenCounter()

    @staticmethod
    def _unwrap(
        candidate: RetrievedChunk | RerankedChunk,
    ) -> tuple[RetrievedChunk, float]:
        if isinstance(candidate, RerankedChunk):
            return candidate.chunk, float(candidate.rerank_score)
        return candidate, float(candidate.score)

    def build(
        self,
        candidates: Sequence[RetrievedChunk | RerankedChunk],
    ) -> AssembledContext:
        if not candidates:
            return AssembledContext(
                should_answer=False,
                refusal_reason="no_evidence_retrieved",
                context_text="",
                citations=[],
                total_tokens=0,
                dropped_duplicates=0,
                dropped_low_relevance=0,
                dropped_per_doc_cap=0,
                dropped_token_budget=0,
            )

        unwrapped = [self._unwrap(candidate) for candidate in candidates]
        top_score = max(score for _, score in unwrapped)

        if top_score < self.min_top_score:
            return AssembledContext(
                should_answer=False,
                refusal_reason="below_relevance_threshold",
                context_text="",
                citations=[],
                total_tokens=0,
                dropped_duplicates=0,
                dropped_low_relevance=len(unwrapped),
                dropped_per_doc_cap=0,
                dropped_token_budget=0,
            )

        dropped_low_relevance = 0
        dropped_duplicates = 0
        dropped_per_doc_cap = 0
        dropped_token_budget = 0

        seen_hashes: set[str] = set()
        accepted_by_version: dict[uuid.UUID, list[str]] = {}
        per_doc_counts: dict[uuid.UUID, int] = {}

        blocks: list[str] = []
        citations: list[ContextCitation] = []

        for chunk, score in unwrapped:
            if score < self.min_chunk_score:
                dropped_low_relevance += 1
                continue

            if chunk.content_hash in seen_hashes:
                dropped_duplicates += 1
                continue

            prior_texts = accepted_by_version.get(chunk.document_version_id, [])
            if any(
                _token_jaccard(chunk.content, prior) >= self.max_overlap_ratio
                for prior in prior_texts
            ):
                dropped_duplicates += 1
                continue

            current_doc_count = per_doc_counts.get(chunk.document_id, 0)
            if (
                self.max_chunks_per_document is not None
                and current_doc_count >= self.max_chunks_per_document
            ):
                dropped_per_doc_cap += 1
                continue

            citation_index = len(citations) + 1
            block_text = _format_evidence_block(
                citation_index,
                chunk,
                chunk.content,
            )
            candidate_context = (
                "\n\n".join([*blocks, block_text]) if blocks else block_text
            )
            candidate_tokens = self.tokenizer.count_tokens(candidate_context)

            if candidate_tokens > self.max_context_tokens:
                if not blocks:
                    # Truncate the first chunk if budget allows header + excerpt.
                    header_only = _format_evidence_block(citation_index, chunk, "")
                    header_tokens = self.tokenizer.count_tokens(header_only)
                    available = self.max_context_tokens - header_tokens
                    if available >= 20:
                        excerpt = self.tokenizer.split_windows(
                            chunk.content,
                            max_tokens=available,
                            overlap_tokens=0,
                        )[0]
                        block_text = _format_evidence_block(
                            citation_index,
                            chunk,
                            excerpt,
                        )
                        blocks.append(block_text)
                        seen_hashes.add(chunk.content_hash)
                        accepted_by_version.setdefault(
                            chunk.document_version_id, []
                        ).append(excerpt)
                        per_doc_counts[chunk.document_id] = current_doc_count + 1
                        citations.append(
                            self._to_citation(
                                citation_index,
                                chunk,
                                score,
                                excerpt,
                            )
                        )
                        continue

                dropped_token_budget += 1
                continue

            blocks.append(block_text)
            seen_hashes.add(chunk.content_hash)
            accepted_by_version.setdefault(
                chunk.document_version_id, []
            ).append(chunk.content)
            per_doc_counts[chunk.document_id] = current_doc_count + 1
            citations.append(
                self._to_citation(
                    citation_index,
                    chunk,
                    score,
                    chunk.content,
                )
            )

        if not citations:
            return AssembledContext(
                should_answer=False,
                refusal_reason="exceeded_token_budget",
                context_text="",
                citations=[],
                total_tokens=0,
                dropped_duplicates=dropped_duplicates,
                dropped_low_relevance=dropped_low_relevance,
                dropped_per_doc_cap=dropped_per_doc_cap,
                dropped_token_budget=dropped_token_budget,
            )

        context_text = "\n\n".join(blocks)
        total_tokens = self.tokenizer.count_tokens(context_text)

        return AssembledContext(
            should_answer=True,
            refusal_reason=None,
            context_text=context_text,
            citations=citations,
            total_tokens=total_tokens,
            dropped_duplicates=dropped_duplicates,
            dropped_low_relevance=dropped_low_relevance,
            dropped_per_doc_cap=dropped_per_doc_cap,
            dropped_token_budget=dropped_token_budget,
        )

    @staticmethod
    def _to_citation(
        citation_index: int,
        chunk: RetrievedChunk,
        score: float,
        excerpt: str,
    ) -> ContextCitation:
        return ContextCitation(
            citation_index=citation_index,
            organization_id=chunk.organization_id,
            document_id=chunk.document_id,
            document_version_id=chunk.document_version_id,
            version_number=chunk.version_number,
            chunk_id=chunk.chunk_id,
            chunk_index=chunk.chunk_index,
            content_hash=chunk.content_hash,
            document_title=chunk.document_title,
            original_filename=chunk.original_filename,
            file_type=chunk.file_type,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            section_title=chunk.section_title,
            publication_status=chunk.publication_status,
            relevance_score=score,
            excerpt=excerpt,
        )
