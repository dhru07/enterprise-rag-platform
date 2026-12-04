import math
import re
from collections import Counter
from datetime import UTC

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.database.models.document import Document
from app.database.models.document_chunk import DocumentChunkRecord
from app.database.models.document_version import DocumentVersion
from app.retrieval.filters import (
    RetrievalFilters,
    allowed_publication_statuses,
    has_empty_metadata_filter,
    resolve_effective_document_ids,
)
from app.retrieval.schemas import RetrievedChunk

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric/word terms for BM25."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


class SparseBM25Retriever:
    """Okapi BM25 lexical retriever over authorized PostgreSQL document chunks."""

    def __init__(
        self,
        *,
        session: Session,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be greater than zero.")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0.0 and 1.0.")

        self.session = session
        self.k1 = k1
        self.b = b

    def _load_authorized_candidates(self, filters: RetrievalFilters):
        is_empty, effective_doc_ids = resolve_effective_document_ids(filters)
        if is_empty or has_empty_metadata_filter(filters):
            return []

        stmt = (
            select(DocumentChunkRecord, DocumentVersion, Document)
            .join(
                DocumentVersion,
                DocumentChunkRecord.document_version_id == DocumentVersion.id,
            )
            .join(
                Document,
                DocumentVersion.document_id == Document.id,
            )
            .where(
                Document.organization_id == filters.organization_id,
                Document.status == "active",
                DocumentVersion.processing_status == "completed",
                DocumentVersion.publication_status.in_(
                    allowed_publication_statuses(filters)
                ),
            )
        )

        if effective_doc_ids is not None:
            stmt = stmt.where(Document.id.in_(effective_doc_ids))

        if filters.file_types is not None:
            normalized_types = sorted(
                {ft.lower().lstrip(".") for ft in filters.file_types}
            )
            stmt = stmt.where(
                DocumentChunkRecord.chunk_metadata["file_type"].astext.in_(
                    normalized_types
                )
            )

        if filters.section_titles is not None:
            stmt = stmt.where(
                DocumentChunkRecord.section_title.in_(list(filters.section_titles))
            )

        if filters.as_of is not None:
            as_of = (
                filters.as_of.replace(tzinfo=UTC)
                if filters.as_of.tzinfo is None
                else filters.as_of
            )
            stmt = stmt.where(
                or_(
                    DocumentVersion.effective_from.is_(None),
                    DocumentVersion.effective_from <= as_of,
                ),
                or_(
                    DocumentVersion.effective_to.is_(None),
                    DocumentVersion.effective_to > as_of,
                ),
            )

        if self.session.in_transaction():
            return self.session.execute(stmt).all()

        with self.session.begin():
            return self.session.execute(stmt).all()

    def retrieve(
        self,
        query: str,
        *,
        filters: RetrievalFilters,
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_terms = tokenize_for_bm25(query)
        if not query_terms:
            return []

        rows = self._load_authorized_candidates(filters)
        if not rows:
            return []

        tokenized_docs: list[list[str]] = []
        term_freqs: list[Counter[str]] = []
        doc_freqs: Counter[str] = Counter()

        for chunk, _, _ in rows:
            tokens = tokenize_for_bm25(chunk.content)
            tokenized_docs.append(tokens)
            tf = Counter(tokens)
            term_freqs.append(tf)
            for term in tf:
                doc_freqs[term] += 1

        num_docs = len(rows)
        avg_doc_len = sum(len(doc) for doc in tokenized_docs) / num_docs
        if avg_doc_len == 0.0:
            return []

        unique_query_terms = list(dict.fromkeys(query_terms))
        scored_rows: list[tuple[float, object, object, object]] = []

        for idx, (chunk, version, document) in enumerate(rows):
            doc_len = len(tokenized_docs[idx])
            if doc_len == 0:
                continue

            tf_map = term_freqs[idx]
            score = 0.0
            for term in unique_query_terms:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = doc_freqs[term]
                idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + self.k1 * (
                    1.0 - self.b + self.b * (doc_len / avg_doc_len)
                )
                score += idf * ((tf * (self.k1 + 1.0)) / denom)

            if score > 0.0:
                scored_rows.append((score, chunk, version, document))

        scored_rows.sort(key=lambda item: (-item[0], str(item[1].id)))

        results: list[RetrievedChunk] = []
        for rank, (score, chunk, version, document) in enumerate(
            scored_rows[:top_k],
            start=1,
        ):
            file_type = str(chunk.chunk_metadata.get("file_type", ""))
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    organization_id=document.organization_id,
                    document_id=document.id,
                    document_version_id=version.id,
                    version_number=version.version_number,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    content_hash=chunk.content_hash,
                    document_title=document.title,
                    original_filename=version.original_filename,
                    file_type=file_type,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    section_title=chunk.section_title,
                    publication_status=version.publication_status,
                    score=score,
                    retrieval_source="sparse",
                    sparse_rank=rank,
                    sparse_score=score,
                )
            )

        return results
