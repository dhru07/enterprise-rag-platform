import io
import uuid
from datetime import UTC, datetime

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import delete, select

from app.core.config import get_settings
from app.database.models.document import Document
from app.database.models.document_chunk import DocumentChunkRecord
from app.database.models.document_extraction import DocumentExtraction
from app.database.models.document_version import DocumentVersion
from app.database.models.ingestion_job import IngestionJob
from app.database.models.organization import Organization
from app.database.models.user import User
from app.generation import (
    AnswerService,
    FallbackLLMClient,
    LLMProviderError,
    LLMResponse,
)
from app.ingestion.chunking import WhitespaceTokenCounter
from app.ingestion.embeddings import l2_normalize
from app.ingestion.pipeline import ingest_document
from app.ingestion.storage_backends.local import LocalStorageBackend
from app.ingestion.vector_store import QdrantVectorStore
from app.retrieval import (
    ContextBuilder,
    DenseRetriever,
    FlashRankReranker,
    HybridRetriever,
    RetrievalFilters,
    SparseBM25Retriever,
)
from app.services.document_publication_service import (
    publish_document_version,
    withdraw_document_version,
)
from evaluation.retrieval.benchmark import compare_retrievers
from evaluation.retrieval.metrics import RetrievalEvalCase


class _SemanticTopicEmbeddingClient:
    """Deterministic 4-axis semantic embedder for testing dense vs sparse."""

    model_name = "test-semantic-embedder"
    dimensions = 4

    @staticmethod
    def _embed_one(text: str) -> list[float]:
        lowered = text.lower()
        leave_axis = (
            2.0
            if any(w in lowered for w in ("leave", "vacation", "pto", "allowance", "holiday"))
            else 0.05
        )
        incident_axis = (
            2.0
            if any(w in lowered for w in ("incident", "security", "breach", "escalate", "responder"))
            else 0.05
        )
        billing_axis = (
            2.0
            if any(w in lowered for w in ("invoice", "billing", "expense", "reimbursement"))
            else 0.05
        )
        general_axis = 0.2
        return l2_normalize([leave_axis, incident_axis, billing_axis, general_axis])

    def embed_documents(self, texts, *, title=None):
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text):
        return self._embed_one(text)


@pytest.fixture
def retrieval_corpus(db_session_factory, tmp_path):
    """Create two isolated orgs with published, superseded, withdrawn, and draft versions."""
    settings = get_settings()
    collection_name = f"test_retrieval_{uuid.uuid4().hex}"
    qdrant_client = QdrantClient(url=settings.qdrant_url)
    vector_store = QdrantVectorStore(
        url=settings.qdrant_url,
        collection_name=collection_name,
        dimensions=4,
        client=qdrant_client,
    )
    storage = LocalStorageBackend(root=tmp_path / "storage")
    embedding_client = _SemanticTopicEmbeddingClient()
    tokenizer = WhitespaceTokenCounter()

    org_a_id = uuid.uuid4()
    org_b_id = uuid.uuid4()
    user_a_id = uuid.uuid4()
    user_b_id = uuid.uuid4()

    doc_leave_id = uuid.uuid4()
    doc_incident_id = uuid.uuid4()
    doc_withdrawn_id = uuid.uuid4()
    doc_draft_id = uuid.uuid4()
    doc_org_b_id = uuid.uuid4()

    with db_session_factory() as session:
        session.add_all([
            Organization(
                id=org_a_id,
                name="Org Alpha",
                slug=f"org-a-{uuid.uuid4().hex}",
                status="active",
            ),
            Organization(
                id=org_b_id,
                name="Org Beta",
                slug=f"org-b-{uuid.uuid4().hex}",
                status="active",
            ),
            User(
                id=user_a_id,
                email=f"alpha-{uuid.uuid4().hex}@example.com",
                password_hash="hash",
                is_active=True,
            ),
            User(
                id=user_b_id,
                email=f"beta-{uuid.uuid4().hex}@example.com",
                password_hash="hash",
                is_active=True,
            ),
            Document(
                id=doc_leave_id,
                organization_id=org_a_id,
                title="Annual Leave Policy",
                status="active",
                created_by=user_a_id,
            ),
            Document(
                id=doc_incident_id,
                organization_id=org_a_id,
                title="Incident Response Guide",
                status="active",
                created_by=user_a_id,
            ),
            Document(
                id=doc_withdrawn_id,
                organization_id=org_a_id,
                title="Deprecated Travel Policy",
                status="active",
                created_by=user_a_id,
            ),
            Document(
                id=doc_draft_id,
                organization_id=org_a_id,
                title="Unpublished Draft Policy",
                status="active",
                created_by=user_a_id,
            ),
            Document(
                id=doc_org_b_id,
                organization_id=org_b_id,
                title="Beta Confidential Leave Policy",
                status="active",
                created_by=user_b_id,
            ),
        ])
        session.commit()

    def _ingest(org_id, doc_id, user_id, filename, text: str):
        with db_session_factory() as session:
            return ingest_document(
                session,
                storage=storage,
                organization_id=org_id,
                document_id=doc_id,
                uploaded_by=user_id,
                filename=filename,
                file=io.BytesIO(text.encode("utf-8")),
                embedding_client=embedding_client,
                vector_store=vector_store,
                chunking_strategy="section_aware",
                chunk_size_tokens=100,
                chunk_overlap_tokens=10,
                tokenizer=tokenizer,
            )

    # Doc 1: V1 published at Jan 1, superseded at Jun 1 by V2.
    leave_v1 = _ingest(
        org_a_id,
        doc_leave_id,
        user_a_id,
        "leave_v1.txt",
        "## Leave Allowance\n\nFull-time staff receive 20 annual leave days.",
    )
    leave_v2 = _ingest(
        org_a_id,
        doc_leave_id,
        user_a_id,
        "leave_v2.txt",
        "## Leave Allowance\n\nFull-time staff receive 25 annual leave days.",
    )
    with db_session_factory() as session:
        publish_document_version(
            session,
            leave_v1.version.id,
            now=datetime(2026, 1, 1, tzinfo=UTC),
            vector_store=vector_store,
        )
        publish_document_version(
            session,
            leave_v2.version.id,
            now=datetime(2026, 6, 1, tzinfo=UTC),
            vector_store=vector_store,
        )

    # Doc 2: Published incident guide with exact code ERR-403-AUTH.
    incident_v1 = _ingest(
        org_a_id,
        doc_incident_id,
        user_a_id,
        "incident.txt",
        (
            "## Escalation Runbook\n\n"
            "Escalate any security breach to the on-call responder immediately. "
            "Error code ERR-403-AUTH indicates unauthorized token replay."
        ),
    )
    with db_session_factory() as session:
        publish_document_version(
            session,
            incident_v1.version.id,
            now=datetime(2026, 2, 1, tzinfo=UTC),
            vector_store=vector_store,
        )

    # Doc 3: Published then withdrawn (must never appear in retrieval).
    withdrawn_v1 = _ingest(
        org_a_id,
        doc_withdrawn_id,
        user_a_id,
        "withdrawn.txt",
        "## Expense Billing\n\nWithdrawn expense reimbursement allowance rules.",
    )
    with db_session_factory() as session:
        publish_document_version(
            session,
            withdrawn_v1.version.id,
            now=datetime(2026, 1, 1, tzinfo=UTC),
            vector_store=vector_store,
        )
        withdraw_document_version(
            session,
            withdrawn_v1.version.id,
            now=datetime(2026, 2, 1, tzinfo=UTC),
            vector_store=vector_store,
        )

    # Doc 4: Draft (never published).
    _ingest(
        org_a_id,
        doc_draft_id,
        user_a_id,
        "draft.txt",
        "## Draft Leave\n\nDraft vacation PTO allowance not yet approved.",
    )

    # Org B doc (must never leak to Org A).
    org_b_v1 = _ingest(
        org_b_id,
        doc_org_b_id,
        user_b_id,
        "beta_leave.txt",
        "## Leave Allowance\n\nBeta organization vacation PTO allowance is 40 days.",
    )
    with db_session_factory() as session:
        publish_document_version(
            session,
            org_b_v1.version.id,
            now=datetime(2026, 1, 1, tzinfo=UTC),
            vector_store=vector_store,
        )

    yield {
        "org_a_id": org_a_id,
        "org_b_id": org_b_id,
        "doc_leave_id": doc_leave_id,
        "doc_incident_id": doc_incident_id,
        "doc_withdrawn_id": doc_withdrawn_id,
        "doc_draft_id": doc_draft_id,
        "doc_org_b_id": doc_org_b_id,
        "leave_v1_id": leave_v1.version.id,
        "leave_v2_id": leave_v2.version.id,
        "vector_store": vector_store,
        "embedding_client": embedding_client,
    }

    if qdrant_client.collection_exists(collection_name):
        qdrant_client.delete_collection(collection_name)

    all_doc_ids = [
        doc_leave_id,
        doc_incident_id,
        doc_withdrawn_id,
        doc_draft_id,
        doc_org_b_id,
    ]
    with db_session_factory() as session:
        v_ids = session.scalars(
            select(DocumentVersion.id).where(
                DocumentVersion.document_id.in_(all_doc_ids)
            )
        ).all()
        if v_ids:
            session.execute(
                delete(DocumentChunkRecord).where(
                    DocumentChunkRecord.document_version_id.in_(v_ids)
                )
            )
            session.execute(
                delete(DocumentExtraction).where(
                    DocumentExtraction.document_version_id.in_(v_ids)
                )
            )
            session.execute(
                delete(IngestionJob).where(
                    IngestionJob.document_version_id.in_(v_ids)
                )
            )
        session.execute(
            delete(DocumentVersion).where(
                DocumentVersion.document_id.in_(all_doc_ids)
            )
        )
        session.execute(delete(Document).where(Document.id.in_(all_doc_ids)))
        session.execute(delete(User).where(User.id.in_([user_a_id, user_b_id])))
        session.execute(
            delete(Organization).where(Organization.id.in_([org_a_id, org_b_id]))
        )
        session.commit()


def test_dense_sparse_and_hybrid_respect_tenant_and_lifecycle(
    db_session, retrieval_corpus
):
    dense = DenseRetriever(
        embedding_client=retrieval_corpus["embedding_client"],
        vector_store=retrieval_corpus["vector_store"],
    )
    sparse = SparseBM25Retriever(session=db_session)
    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)

    filters = RetrievalFilters(organization_id=retrieval_corpus["org_a_id"])

    # Semantic query with no shared keyword ("vacation PTO" -> Leave Allowance V2).
    dense_hits = dense.retrieve("vacation PTO policy", filters=filters, top_k=5)
    assert len(dense_hits) >= 1
    assert dense_hits[0].document_id == retrieval_corpus["doc_leave_id"]
    assert dense_hits[0].document_version_id == retrieval_corpus["leave_v2_id"]
    assert "25 annual leave days" in dense_hits[0].content

    # Exact code query -> Sparse BM25 finds ERR-403-AUTH immediately.
    sparse_hits = sparse.retrieve("ERR-403-AUTH", filters=filters, top_k=5)
    assert len(sparse_hits) == 1
    assert sparse_hits[0].document_id == retrieval_corpus["doc_incident_id"]

    # Hybrid handles both semantic and exact queries while excluding forbidden docs.
    forbidden = {
        retrieval_corpus["doc_withdrawn_id"],
        retrieval_corpus["doc_draft_id"],
        retrieval_corpus["doc_org_b_id"],
    }
    for query in ("vacation PTO", "ERR-403-AUTH", "expense reimbursement"):
        hits = hybrid.retrieve(query, filters=filters, top_k=5)
        assert all(hit.document_id not in forbidden for hit in hits)
        assert all(
            hit.organization_id == retrieval_corpus["org_a_id"]
            for hit in hits
        )
        assert all(hit.publication_status == "published" for hit in hits)


def test_acl_and_metadata_filters_restrict_all_retrievers(
    db_session, retrieval_corpus
):
    dense = DenseRetriever(
        embedding_client=retrieval_corpus["embedding_client"],
        vector_store=retrieval_corpus["vector_store"],
    )
    sparse = SparseBM25Retriever(session=db_session)
    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)

    # Empty ACL must return zero results everywhere.
    empty_acl = RetrievalFilters(
        organization_id=retrieval_corpus["org_a_id"],
        allowed_document_ids=[],
    )
    assert dense.retrieve("leave", filters=empty_acl) == []
    assert sparse.retrieve("leave", filters=empty_acl) == []
    assert hybrid.retrieve("leave", filters=empty_acl) == []

    # Restricted ACL to doc_leave_id cannot be bypassed by requesting doc_incident_id.
    restricted = RetrievalFilters(
        organization_id=retrieval_corpus["org_a_id"],
        allowed_document_ids=[retrieval_corpus["doc_leave_id"]],
        document_ids=[retrieval_corpus["doc_incident_id"]],
    )
    assert hybrid.retrieve("ERR-403-AUTH", filters=restricted) == []

    # Section title filter targets exact section only.
    section_filtered = RetrievalFilters(
        organization_id=retrieval_corpus["org_a_id"],
        section_titles=["Escalation Runbook"],
    )
    section_hits = hybrid.retrieve("security breach", filters=section_filtered)
    assert len(section_hits) == 1
    assert section_hits[0].section_title == "Escalation Runbook"


def test_historical_as_of_retrieval_returns_superseded_but_never_withdrawn(
    db_session, retrieval_corpus
):
    dense = DenseRetriever(
        embedding_client=retrieval_corpus["embedding_client"],
        vector_store=retrieval_corpus["vector_store"],
    )
    sparse = SparseBM25Retriever(session=db_session)
    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)

    as_of_march = RetrievalFilters(
        organization_id=retrieval_corpus["org_a_id"],
        as_of=datetime(2026, 3, 1, tzinfo=UTC),
    )

    hits = hybrid.retrieve("annual leave days", filters=as_of_march, top_k=5)
    leave_hits = [
        h for h in hits if h.document_id == retrieval_corpus["doc_leave_id"]
    ]
    assert len(leave_hits) == 1
    assert leave_hits[0].document_version_id == retrieval_corpus["leave_v1_id"]
    assert "20 annual leave days" in leave_hits[0].content

    # Even with include_historical=True, withdrawn documents remain excluded.
    historical = RetrievalFilters(
        organization_id=retrieval_corpus["org_a_id"],
        include_historical=True,
    )
    withdrawn_hits = hybrid.retrieve(
        "withdrawn expense reimbursement",
        filters=historical,
        top_k=5,
    )
    assert all(
        h.document_id != retrieval_corpus["doc_withdrawn_id"]
        for h in withdrawn_hits
    )


def test_baseline_retrieval_evaluation_benchmark(db_session, retrieval_corpus):
    dense = DenseRetriever(
        embedding_client=retrieval_corpus["embedding_client"],
        vector_store=retrieval_corpus["vector_store"],
    )
    sparse = SparseBM25Retriever(session=db_session)
    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)

    forbidden = {
        str(retrieval_corpus["doc_withdrawn_id"]),
        str(retrieval_corpus["doc_draft_id"]),
        str(retrieval_corpus["doc_org_b_id"]),
    }
    cases = [
        RetrievalEvalCase(
            case_id="semantic-leave",
            category="semantic",
            query="vacation PTO allowance",
            relevant_ids={str(retrieval_corpus["doc_leave_id"])},
            forbidden_ids=forbidden,
        ),
        RetrievalEvalCase(
            case_id="exact-code",
            category="exact_keyword",
            query="ERR-403-AUTH",
            relevant_ids={str(retrieval_corpus["doc_incident_id"])},
            forbidden_ids=forbidden,
        ),
        RetrievalEvalCase(
            case_id="semantic-incident",
            category="semantic",
            query="how to escalate a security breach to on-call responder",
            relevant_ids={str(retrieval_corpus["doc_incident_id"])},
            forbidden_ids=forbidden,
        ),
    ]

    filters = RetrievalFilters(organization_id=retrieval_corpus["org_a_id"])
    summaries = compare_retrievers(
        {"dense": dense, "sparse": sparse, "hybrid": hybrid},
        cases,
        filters=filters,
        k=3,
    )

    assert summaries["hybrid"].total_forbidden_leaks == 0
    assert summaries["dense"].total_forbidden_leaks == 0
    assert summaries["sparse"].total_forbidden_leaks == 0
    assert summaries["hybrid"].mean_recall_at_k == 1.0
    assert summaries["hybrid"].mrr == 1.0


def test_hybrid_rerank_and_context_assembly_end_to_end(
    db_session, retrieval_corpus
):
    dense = DenseRetriever(
        embedding_client=retrieval_corpus["embedding_client"],
        vector_store=retrieval_corpus["vector_store"],
    )
    sparse = SparseBM25Retriever(session=db_session)
    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)
    reranker = FlashRankReranker(
        model_name="ms-marco-MiniLM-L-12-v2",
        cache_dir="/tmp/flashrank",
    )
    context_builder = ContextBuilder(
        max_context_tokens=500,
        min_top_score=0.2,
        min_chunk_score=0.05,
        tokenizer=WhitespaceTokenCounter(),
    )

    filters = RetrievalFilters(organization_id=retrieval_corpus["org_a_id"])

    # Answerable question -> passes reranker + relevance gate with traceable citations.
    candidates = hybrid.retrieve(
        "How many annual leave days do staff receive?",
        filters=filters,
        top_k=5,
    )
    reranked = reranker.rerank(
        "How many annual leave days do staff receive?",
        candidates,
        top_k=3,
    )
    assembled = context_builder.build(reranked)

    assert assembled.should_answer is True
    assert assembled.citations[0].document_id == retrieval_corpus["doc_leave_id"]
    assert (
        assembled.citations[0].document_version_id
        == retrieval_corpus["leave_v2_id"]
    )
    assert "25 annual leave days" in assembled.context_text
    assert assembled.total_tokens <= 500

    # Unrelated question -> rejected by relevance / no-answer gate.
    unrelated_candidates = hybrid.retrieve(
        "quantum astrophysics black hole Hawking radiation",
        filters=filters,
        top_k=5,
    )
    unrelated_reranked = reranker.rerank(
        "quantum astrophysics black hole Hawking radiation",
        unrelated_candidates,
        top_k=3,
    )
    refused = context_builder.build(unrelated_reranked)

    assert refused.should_answer is False
    assert refused.refusal_reason in {
        "no_evidence_retrieved",
        "below_relevance_threshold",
    }


def test_answer_service_end_to_end_with_fallback_and_citations(
    db_session, retrieval_corpus
):
    dense = DenseRetriever(
        embedding_client=retrieval_corpus["embedding_client"],
        vector_store=retrieval_corpus["vector_store"],
    )
    sparse = SparseBM25Retriever(session=db_session)
    hybrid = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse)
    reranker = FlashRankReranker(
        model_name="ms-marco-MiniLM-L-12-v2",
        cache_dir="/tmp/flashrank",
    )
    context_builder = ContextBuilder(
        max_context_tokens=500,
        min_top_score=0.2,
        min_chunk_score=0.05,
        tokenizer=WhitespaceTokenCounter(),
    )

    class _DownGemini:
        provider_name = "gemini"
        model_name = "gemini-2.5-flash"

        def generate(self, **kwargs):
            raise LLMProviderError("Simulated Gemini outage")

    class _LiveGroqStub:
        provider_name = "groq"
        model_name = "llama-3.3-70b-versatile"

        def generate(self, *, system_prompt, messages, **kwargs):
            assert "25 annual leave days" in messages[-1]["content"]
            return LLMResponse(
                text="Full-time staff receive 25 annual leave days [1].",
                provider="groq",
                model="llama-3.3-70b-versatile",
                prompt_tokens=120,
                completion_tokens=12,
                total_tokens=132,
            )

    service = AnswerService(
        retriever=hybrid,
        reranker=reranker,
        context_builder=context_builder,
        llm_client=FallbackLLMClient(
            primary=_DownGemini(),
            fallback=_LiveGroqStub(),
        ),
    )

    filters = RetrievalFilters(organization_id=retrieval_corpus["org_a_id"])
    result = service.answer(
        question="How many annual leave days do staff receive?",
        filters=filters,
    )

    assert result.answered is True
    assert result.status == "answered"
    assert result.provider == "groq"
    assert result.used_fallback is True
    assert "25 annual leave days" in result.answer
    assert len(result.citations) == 1
    assert result.citations[0].document_id == retrieval_corpus["doc_leave_id"]
    assert (
        result.citations[0].document_version_id
        == retrieval_corpus["leave_v2_id"]
    )
    assert result.citations[0].organization_id == retrieval_corpus["org_a_id"]
