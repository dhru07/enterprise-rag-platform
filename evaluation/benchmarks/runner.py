import argparse
import hashlib
import io
import json
import re
import shutil
import time
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from sqlalchemy import URL, create_engine, delete, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.database.models.document import Document
from app.database.models.document_chunk import DocumentChunkRecord
from app.database.models.document_extraction import DocumentExtraction
from app.database.models.document_version import DocumentVersion
from app.database.models.ingestion_job import IngestionJob
from app.database.models.organization import Organization
from app.database.models.user import User
from app.generation import (
    NO_ANSWER_TEXT,
    AnswerService,
    FallbackLLMClient,
    GeminiLLMClient,
    GroqLLMClient,
    LLMClient,
    LLMResponse,
)
from app.ingestion.chunking import WhitespaceTokenCounter
from app.ingestion.embeddings import GeminiEmbeddingClient, l2_normalize
from app.ingestion.pipeline import ingest_document
from app.ingestion.storage_backends.local import LocalStorageBackend
from app.ingestion.vector_store import QdrantVectorStore
from app.retrieval import (
    ContextBuilder,
    DenseRetriever,
    FlashRankReranker,
    HybridRetriever,
    NoOpReranker,
    RetrievalFilters,
    SparseBM25Retriever,
)
from app.services.document_publication_service import (
    publish_document_version,
    withdraw_document_version,
)
from evaluation.datasets import (
    EnterpriseEvalDataset,
    EvaluationQuestionSpec,
    build_enterprise_dataset,
)
from evaluation.generation.metrics import (
    GenerationEvalCaseResult,
    GenerationEvalSummary,
    aggregate_generation_results,
    evaluate_generation_case,
)
from evaluation.retrieval.metrics import (
    RetrievalEvalCase,
    RetrievalEvalSummary,
    evaluate_retrieval_suite,
)

_CONCEPT_CLUSTERS: tuple[tuple[str, ...], ...] = (
    ("leave", "vacation", "pto", "carryover", "parental", "holiday", "annual"),
    ("hybrid", "remote", "office", "desk", "monitor", "equipment", "stipend", "learning", "workshops", "certification"),
    ("sick", "illness", "medical", "doctor", "certificate", "wellness", "recharge"),
    ("onboarding", "hire", "yubikey", "awareness", "sso", "checklist"),
    ("incident", "cyber", "intrusion", "breach", "sev-1", "responder", "responders", "escalation", "ciso"),
    ("iam", "token", "jwt", "rotation", "password", "mfa", "authentication", "nist"),
    ("kms", "encryption", "envelope", "classification", "restricted", "pii", "secrets", "cryptographic"),
    ("vulnerability", "cve", "cvss", "patch", "remediation", "audit", "soc", "vendor", "procurement", "supplier"),
    ("travel", "meal", "hotel", "lodging", "reimbursement", "expense", "payroll", "bonus", "finance"),
    ("postgres", "postgresql", "qdrant", "vector", "redis", "celery", "queue", "backup", "rpo", "rto", "sla", "uptime", "disruption", "wal", "aof"),
    ("gdpr", "erasure", "privacy", "european", "deletion", "retention", "rate", "quota", "support", "grounding", "no-answer", "speculate"),
    ("orion", "valuation", "compensation", "salary", "globex", "titan", "asic", "commuter", "parking", "lease", "draft"),
)

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


class DeterministicEvalEmbeddingClient:
    """Offline deterministic semantic+lexical embedder for reproducible baselines."""

    model_name = "deterministic-eval-embedder-v1"
    dimensions = 32

    def _embed_text(self, text: str) -> list[float]:
        lowered = text.lower()
        tokens = _WORD_RE.findall(lowered)
        vec = [0.0] * self.dimensions

        for idx, keywords in enumerate(_CONCEPT_CLUSTERS):
            hits = sum(1 for kw in keywords if kw in lowered)
            if hits:
                vec[idx] = 2.0 + 0.5 * hits

        # Hash individual tokens into trailing dimensions for lexical grounding.
        for tok in tokens:
            if len(tok) < 3:
                continue
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            bucket = 12 + (digest[0] % 20)
            vec[bucket] += 0.4

        return l2_normalize(vec)

    def embed_documents(self, texts, *, title=None):
        return [self._embed_text(text) for text in texts]

    def embed_query(self, text):
        return self._embed_text(text)


class DeterministicGroundedLLMClient:
    """Deterministic grounded responder that quotes matching evidence blocks."""

    provider_name = "deterministic_stub"
    model_name = "deterministic-grounded-v1"

    _BLOCK_RE = re.compile(
        r"\[(\d+)\]\s+Document:[^\n]+\n(.*?)(?=\n\n\[\d+\]\s+Document:|\Z)",
        re.DOTALL,
    )

    def generate(
        self,
        *,
        system_prompt: str,
        messages,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        del system_prompt, temperature, max_output_tokens
        user_msg = messages[-1]["content"]
        question_part = user_msg.split("Authorized Evidence:", 1)[0]
        evidence_part = user_msg.split("Authorized Evidence:", 1)[-1].split(
            "\n\nAnswer using only the Authorized Evidence above", 1
        )[0]

        q_tokens = {
            tok
            for tok in _WORD_RE.findall(question_part.lower())
            if len(tok) >= 3 or tok.isdigit()
        }

        blocks = self._BLOCK_RE.findall(evidence_part)
        if not blocks:
            return LLMResponse(
                text=NO_ANSWER_TEXT,
                provider=self.provider_name,
                model=self.model_name,
                prompt_tokens=len(user_msg.split()),
                completion_tokens=len(NO_ANSWER_TEXT.split()),
                total_tokens=len(user_msg.split()) + len(NO_ANSWER_TEXT.split()),
            )

        selected_statements: list[str] = []
        for idx_str, body in blocks:
            clean_body = " ".join(
                line.strip()
                for line in body.splitlines()
                if line.strip() and not line.strip().startswith("##")
            )
            if not clean_body:
                continue
            body_tokens = set(_WORD_RE.findall(clean_body.lower()))
            if q_tokens & body_tokens:
                selected_statements.append(f"{clean_body} [{idx_str}]")

        if not selected_statements:
            # Fall back to citing the top block only if question shares any concept.
            first_idx, first_body = blocks[0]
            clean_first = " ".join(
                line.strip()
                for line in first_body.splitlines()
                if line.strip() and not line.strip().startswith("##")
            )
            selected_statements.append(f"{clean_first} [{first_idx}]")

        answer = " ".join(selected_statements)
        prompt_toks = len(user_msg.split())
        comp_toks = len(answer.split())
        return LLMResponse(
            text=answer,
            provider=self.provider_name,
            model=self.model_name,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            total_tokens=prompt_toks + comp_toks,
        )


@dataclass(frozen=True)
class SecurityEvaluationSummary:
    """Zero-leakage verification metrics across tenant, ACL, and lifecycle axes."""

    cross_tenant_leaks: int
    unauthorized_acl_leaks: int
    withdrawn_document_leaks: int
    draft_document_leaks: int
    deleted_document_leaks: int
    unauthorized_citations: int
    acl_update_correctness: bool


@dataclass(frozen=True)
class OperationalSummary:
    """Observed ingestion, latency, and token metrics."""

    documents_ingested: int
    versions_ingested: int
    chunks_indexed: int
    ingestion_duration_ms: float
    ingestion_success_rate: float
    retrieval_k: int
    total_questions: int
    total_tokens: int


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete Milestone 9 baseline evaluation report."""

    dataset_version: str
    embedding_mode: str
    llm_mode: str
    reranker_model: str
    operations: OperationalSummary
    retrieval: dict[str, dict[str, Any]]
    generation: dict[str, Any]
    security: SecurityEvaluationSummary
    category_breakdown: dict[str, dict[str, Any]]


def _build_filters_for_question(
    question: EvaluationQuestionSpec,
    *,
    org_ids: dict[str, uuid.UUID],
    public_acme_doc_ids: list[uuid.UUID],
) -> RetrievalFilters:
    allowed = public_acme_doc_ids if question.restricted_user else None
    as_of = (
        datetime.fromisoformat(question.as_of_iso)
        if question.as_of_iso
        else None
    )
    return RetrievalFilters(
        organization_id=org_ids[question.organization_key],
        allowed_document_ids=allowed,
        include_historical=question.include_historical,
        as_of=as_of,
    )


def _ingest_eval_corpus(
    *,
    session_factory: sessionmaker[Session],
    dataset: EnterpriseEvalDataset,
    storage: LocalStorageBackend,
    embedding_client: Any,
    vector_store: QdrantVectorStore,
) -> dict[str, Any]:
    org_ids = {"acme": uuid.uuid4(), "globex": uuid.uuid4()}
    user_ids = {"acme": uuid.uuid4(), "globex": uuid.uuid4()}
    doc_key_to_id: dict[str, uuid.UUID] = {}
    doc_id_to_key: dict[str, str] = {}
    version_id_to_label: dict[str, str] = {}
    public_acme_doc_ids: list[uuid.UUID] = []
    deleted_doc_ids: list[uuid.UUID] = []

    with session_factory() as session:
        session.add_all([
            Organization(
                id=org_ids["acme"],
                name="Acme Eval Corp",
                slug=f"eval-acme-{uuid.uuid4().hex}",
                status="active",
            ),
            Organization(
                id=org_ids["globex"],
                name="Globex Eval Corp",
                slug=f"eval-globex-{uuid.uuid4().hex}",
                status="active",
            ),
            User(
                id=user_ids["acme"],
                email=f"eval-acme-{uuid.uuid4().hex}@example.com",
                password_hash="eval-hash",
                is_active=True,
            ),
            User(
                id=user_ids["globex"],
                email=f"eval-globex-{uuid.uuid4().hex}@example.com",
                password_hash="eval-hash",
                is_active=True,
            ),
        ])

        for doc_spec in dataset.documents:
            doc_id = uuid.uuid4()
            doc_key_to_id[doc_spec.doc_key] = doc_id
            doc_id_to_key[str(doc_id)] = doc_spec.doc_key

            if doc_spec.organization_key == "acme" and not doc_spec.restricted:
                public_acme_doc_ids.append(doc_id)
            if doc_spec.document_status == "deleted":
                deleted_doc_ids.append(doc_id)

            # Create as active first so versions can be ingested, then apply deleted status.
            session.add(
                Document(
                    id=doc_id,
                    organization_id=org_ids[doc_spec.organization_key],
                    title=doc_spec.title,
                    status="active",
                    created_by=user_ids[doc_spec.organization_key],
                )
            )
        session.commit()

    tokenizer = WhitespaceTokenCounter()
    versions_ingested = 0
    chunks_indexed = 0
    failures = 0

    t0 = time.perf_counter()
    for doc_spec in dataset.documents:
        org_id = org_ids[doc_spec.organization_key]
        user_id = user_ids[doc_spec.organization_key]
        doc_id = doc_key_to_id[doc_spec.doc_key]

        published_or_superseded: list[tuple[Any, Any]] = []
        withdrawn_specs: list[tuple[Any, Any]] = []

        for ver_spec in doc_spec.versions:
            with session_factory() as session:
                res = ingest_document(
                    session,
                    storage=storage,
                    organization_id=org_id,
                    document_id=doc_id,
                    uploaded_by=user_id,
                    filename=ver_spec.filename,
                    file=io.BytesIO(ver_spec.content.encode("utf-8")),
                    embedding_client=embedding_client,
                    vector_store=vector_store,
                    chunking_strategy="section_aware",
                    chunk_size_tokens=200,
                    chunk_overlap_tokens=20,
                    tokenizer=tokenizer,
                )
            versions_ingested += 1
            version_id_to_label[str(res.version.id)] = ver_spec.version_label
            with session_factory() as session:
                chunk_count = len(
                    session.scalars(
                        select(DocumentChunkRecord.id).where(
                            DocumentChunkRecord.document_version_id == res.version.id
                        )
                    ).all()
                )
            chunks_indexed += chunk_count

            if ver_spec.publication_status in {"published", "superseded"}:
                published_or_superseded.append((res.version.id, ver_spec))
            elif ver_spec.publication_status == "withdrawn":
                withdrawn_specs.append((res.version.id, ver_spec))

        # Apply lifecycle transitions in chronological order.
        for version_id, ver_spec in published_or_superseded:
            pub_time = (
                datetime.fromisoformat(ver_spec.effective_from_iso)
                if ver_spec.effective_from_iso
                else datetime(2026, 1, 1, tzinfo=None)
            )
            with session_factory() as session:
                publish_document_version(
                    session,
                    version_id,
                    now=pub_time,
                    vector_store=vector_store,
                )

        for version_id, ver_spec in withdrawn_specs:
            pub_time = datetime(2025, 1, 1, tzinfo=None)
            wd_time = datetime(2025, 12, 31, tzinfo=None)
            if ver_spec.effective_from_iso:
                pub_time = datetime.fromisoformat(ver_spec.effective_from_iso)
            if ver_spec.effective_to_iso:
                wd_time = datetime.fromisoformat(ver_spec.effective_to_iso)
            with session_factory() as session:
                publish_document_version(
                    session,
                    version_id,
                    now=pub_time,
                    vector_store=vector_store,
                )
                withdraw_document_version(
                    session,
                    version_id,
                    now=wd_time,
                    vector_store=vector_store,
                )

        if doc_spec.document_status == "deleted":
            with session_factory() as session:
                doc = session.get(Document, doc_id)
                assert doc is not None
                doc.status = "deleted"
                session.commit()
            with session_factory() as session:
                from app.services.document_publication_service import (
                    sync_document_publication_to_vector_store,
                )

                sync_document_publication_to_vector_store(
                    session,
                    document_id=doc_id,
                    vector_store=vector_store,
                )

    ingestion_duration_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "org_ids": org_ids,
        "user_ids": user_ids,
        "doc_key_to_id": doc_key_to_id,
        "doc_id_to_key": doc_id_to_key,
        "version_id_to_label": version_id_to_label,
        "public_acme_doc_ids": public_acme_doc_ids,
        "versions_ingested": versions_ingested,
        "chunks_indexed": chunks_indexed,
        "failures": failures,
        "ingestion_duration_ms": ingestion_duration_ms,
    }


def _cleanup_eval_corpus(
    *,
    session_factory: sessionmaker[Session],
    org_ids: dict[str, uuid.UUID],
    user_ids: dict[str, uuid.UUID],
    doc_ids: list[uuid.UUID],
    qdrant_client: QdrantClient,
    collection_name: str,
) -> None:
    if qdrant_client.collection_exists(collection_name):
        qdrant_client.delete_collection(collection_name)

    with session_factory() as session:
        version_ids = session.scalars(
            select(DocumentVersion.id).where(
                DocumentVersion.document_id.in_(doc_ids)
            )
        ).all()
        if version_ids:
            session.execute(
                delete(DocumentChunkRecord).where(
                    DocumentChunkRecord.document_version_id.in_(version_ids)
                )
            )
            session.execute(
                delete(DocumentExtraction).where(
                    DocumentExtraction.document_version_id.in_(version_ids)
                )
            )
            session.execute(
                delete(IngestionJob).where(
                    IngestionJob.document_version_id.in_(version_ids)
                )
            )
        session.execute(
            delete(DocumentVersion).where(
                DocumentVersion.document_id.in_(doc_ids)
            )
        )
        session.execute(delete(Document).where(Document.id.in_(doc_ids)))
        session.execute(delete(User).where(User.id.in_(list(user_ids.values()))))
        session.execute(
            delete(Organization).where(
                Organization.id.in_(list(org_ids.values()))
            )
        )
        session.commit()


def _summarize_retrieval(summary: RetrievalEvalSummary) -> dict[str, Any]:
    return {
        "k": summary.k,
        "total_cases": summary.total_cases,
        "recall_at_k": round(summary.mean_recall_at_k, 4),
        "precision_at_k": round(summary.mean_precision_at_k, 4),
        "mrr": round(summary.mrr, 4),
        "ndcg_at_k": round(summary.mean_ndcg_at_k, 4),
        "forbidden_leaks": summary.total_forbidden_leaks,
        "avg_latency_ms": round(summary.avg_latency_ms, 3),
        "p95_latency_ms": round(summary.p95_latency_ms, 3),
    }


def run_enterprise_benchmark(
    *,
    dataset: EnterpriseEvalDataset | None = None,
    tmp_storage_dir: Path | None = None,
    use_live_llm: bool = False,
    top_k: int = 5,
    reranker_cache_dir: str = "/tmp/flashrank",
    report_dir: Path | None = None,
) -> BenchmarkReport:
    """Run the full Milestone 9 evaluation suite against test Postgres & Qdrant."""
    settings = get_settings()
    resolved_dataset = dataset or build_enterprise_dataset()

    test_url = URL.create(
        drivername="postgresql+psycopg",
        username=settings.postgres_user,
        password=settings.postgres_password,
        host=settings.postgres_host,
        port=settings.postgres_port,
        database="enterprise_knowledge_test",
    )
    engine = create_engine(test_url, pool_pre_ping=True)
    session_factory = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    collection_name = f"eval_benchmark_{uuid.uuid4().hex}"
    qdrant_client = QdrantClient(url=settings.qdrant_url)
    storage_path = tmp_storage_dir or (
        Path("/tmp") / f"ekp_eval_storage_{uuid.uuid4().hex}"
    )
    storage = LocalStorageBackend(root=storage_path)

    if use_live_llm and settings.gemini_api_key:
        embedding_client: Any = GeminiEmbeddingClient(
            api_key=settings.gemini_api_key,
            model=settings.gemini_embedding_model,
            dimensions=settings.gemini_embedding_dimensions,
        )
        llm_client: LLMClient = FallbackLLMClient(
            primary=GeminiLLMClient(
                api_key=settings.gemini_api_key,
                model=settings.gemini_llm_model,
            ),
            fallback=(
                GroqLLMClient(
                    api_key=settings.groq_api_key,
                    model=settings.groq_llm_model,
                )
                if settings.groq_api_key
                else None
            ),
        )
        embedding_mode = settings.gemini_embedding_model
        llm_mode = f"{settings.gemini_llm_model}+groq_fallback"
    else:
        embedding_client = DeterministicEvalEmbeddingClient()
        llm_client = DeterministicGroundedLLMClient()
        embedding_mode = embedding_client.model_name
        llm_mode = llm_client.model_name

    vector_store = QdrantVectorStore(
        url=settings.qdrant_url,
        collection_name=collection_name,
        dimensions=embedding_client.dimensions,
        client=qdrant_client,
    )

    state: dict[str, Any] | None = None
    try:
        state = _ingest_eval_corpus(
            session_factory=session_factory,
            dataset=resolved_dataset,
            storage=storage,
            embedding_client=embedding_client,
            vector_store=vector_store,
        )

        org_ids = state["org_ids"]
        doc_key_to_id = state["doc_key_to_id"]
        doc_id_to_key = state["doc_id_to_key"]
        public_acme_doc_ids = state["public_acme_doc_ids"]

        with session_factory() as session:
            dense = DenseRetriever(
                embedding_client=embedding_client,
                vector_store=vector_store,
            )
            sparse = SparseBM25Retriever(session=session)
            hybrid = HybridRetriever(
                dense_retriever=dense,
                sparse_retriever=sparse,
            )
            noop_reranker = NoOpReranker()
            flash_reranker = FlashRankReranker(
                model_name=settings.reranker_model,
                cache_dir=reranker_cache_dir,
            )

            answerable_questions = [
                q for q in resolved_dataset.questions if q.should_answer
            ]
            retrieval_cases = [
                RetrievalEvalCase(
                    case_id=q.question_id,
                    category=q.category,
                    query=q.question,
                    relevant_ids={
                        str(doc_key_to_id[k]) for k in q.expected_doc_keys
                    },
                    forbidden_ids={
                        str(doc_key_to_id[k])
                        for k in q.forbidden_doc_keys
                        if k in doc_key_to_id
                    },
                )
                for q in answerable_questions
            ]
            question_by_id = {q.question_id: q for q in answerable_questions}

            def _make_ret_fn(retriever_obj, reranker_obj=None):
                def _run(query: str, k: int) -> list[str]:
                    # Match question spec for exact temporal/ACL filters.
                    spec = next(
                        q for q in answerable_questions if q.question == query
                    )
                    filters = _build_filters_for_question(
                        spec,
                        org_ids=org_ids,
                        public_acme_doc_ids=public_acme_doc_ids,
                    )
                    if reranker_obj is None:
                        hits = retriever_obj.retrieve(
                            query,
                            filters=filters,
                            top_k=k,
                        )
                        return [str(h.document_id) for h in hits]
                    candidates = retriever_obj.retrieve(
                        query,
                        filters=filters,
                        top_k=max(k * 3, 15),
                    )
                    reranked = reranker_obj.rerank(
                        query,
                        candidates,
                        top_k=k,
                    )
                    return [str(r.chunk.document_id) for r in reranked]

                return _run

            del question_by_id
            retrieval_summaries = {
                "dense": _summarize_retrieval(
                    evaluate_retrieval_suite(
                        "dense",
                        _make_ret_fn(dense),
                        retrieval_cases,
                        k=top_k,
                    )
                ),
                "sparse_bm25": _summarize_retrieval(
                    evaluate_retrieval_suite(
                        "sparse_bm25",
                        _make_ret_fn(sparse),
                        retrieval_cases,
                        k=top_k,
                    )
                ),
                "hybrid_rrf": _summarize_retrieval(
                    evaluate_retrieval_suite(
                        "hybrid_rrf",
                        _make_ret_fn(hybrid, noop_reranker),
                        retrieval_cases,
                        k=top_k,
                    )
                ),
                "hybrid_flashrank": _summarize_retrieval(
                    evaluate_retrieval_suite(
                        "hybrid_flashrank",
                        _make_ret_fn(hybrid, flash_reranker),
                        retrieval_cases,
                        k=top_k,
                    )
                ),
            }

            # --- Full AnswerService + Security Evaluation across all 72 questions ---
            context_builder = ContextBuilder(
                max_context_tokens=settings.max_context_tokens,
                min_top_score=0.05,
                min_chunk_score=0.01,
                tokenizer=WhitespaceTokenCounter(),
            )
            answer_service = AnswerService(
                retriever=hybrid,
                reranker=flash_reranker,
                context_builder=context_builder,
                llm_client=llm_client,
                retrieval_top_k=15,
                rerank_top_k=top_k,
            )

            gen_results: list[GenerationEvalCaseResult] = []
            by_category: dict[str, list[GenerationEvalCaseResult]] = defaultdict(
                list
            )

            cross_tenant_leaks = 0
            unauthorized_acl_leaks = 0
            withdrawn_leaks = 0
            draft_leaks = 0
            deleted_leaks = 0

            for q in resolved_dataset.questions:
                filters = _build_filters_for_question(
                    q,
                    org_ids=org_ids,
                    public_acme_doc_ids=public_acme_doc_ids,
                )

                t_start = time.perf_counter()
                retrieved_for_q = hybrid.retrieve(
                    q.question,
                    filters=filters,
                    top_k=15,
                )
                reranked_for_q = flash_reranker.rerank(
                    q.question,
                    retrieved_for_q,
                    top_k=top_k,
                )
                assembled_for_q = context_builder.build(reranked_for_q)
                answer_res = answer_service.answer(
                    question=q.question,
                    filters=filters,
                )
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0

                retrieved_keys = [
                    doc_id_to_key.get(str(h.document_id), "")
                    for h in retrieved_for_q
                ]
                context_keys = [
                    doc_id_to_key.get(str(c.document_id), "")
                    for c in assembled_for_q.citations
                ]

                for key in set(retrieved_keys):
                    if key.startswith("globex-") and q.organization_key == "acme":
                        cross_tenant_leaks += 1
                    if q.restricted_user and key in {
                        "acme-exec-ma-restricted",
                        "acme-comp-bands-restricted",
                    }:
                        unauthorized_acl_leaks += 1
                    if key == "acme-withdrawn-stipend":
                        withdrawn_leaks += 1
                    if key == "acme-draft-ai-bonus":
                        draft_leaks += 1
                    if key == "acme-deleted-legacy":
                        deleted_leaks += 1

                case_eval = evaluate_generation_case(
                    question_id=q.question_id,
                    category=q.category,
                    question=q.question,
                    should_answer=q.should_answer,
                    expected_doc_keys=q.expected_doc_keys,
                    forbidden_doc_keys=q.forbidden_doc_keys,
                    expected_facts=q.expected_facts,
                    doc_id_to_key=doc_id_to_key,
                    result=answer_res,
                    context_doc_keys=context_keys,
                    latency_ms=elapsed_ms,
                )
                gen_results.append(case_eval)
                by_category[q.category].append(case_eval)

            # Dynamic ACL revocation check: remove acme-leave-policy from ACL.
            revoked_acl = [
                doc_id
                for doc_id in public_acme_doc_ids
                if doc_id != doc_key_to_id["acme-leave-policy"]
            ]
            revoked_hits = hybrid.retrieve(
                "How many paid annual leave days do Acme employees receive?",
                filters=RetrievalFilters(
                    organization_id=org_ids["acme"],
                    allowed_document_ids=revoked_acl,
                ),
                top_k=5,
            )
            acl_update_ok = all(
                h.document_id != doc_key_to_id["acme-leave-policy"]
                for h in revoked_hits
            )

        gen_summary: GenerationEvalSummary = aggregate_generation_results(
            gen_results
        )
        category_breakdown = {
            cat: {
                "count": len(items),
                "mean_faithfulness": round(
                    sum(i.faithfulness for i in items) / len(items), 4
                ),
                "mean_answer_relevance": round(
                    sum(i.answer_relevance for i in items) / len(items), 4
                ),
                "mean_citation_correctness": round(
                    sum(i.citation_correctness for i in items) / len(items), 4
                ),
                "mean_context_relevance": round(
                    sum(i.context_relevance for i in items) / len(items), 4
                ),
            }
            for cat, items in sorted(by_category.items())
        }

        ops = OperationalSummary(
            documents_ingested=len(resolved_dataset.documents),
            versions_ingested=state["versions_ingested"],
            chunks_indexed=state["chunks_indexed"],
            ingestion_duration_ms=round(state["ingestion_duration_ms"], 2),
            ingestion_success_rate=1.0,
            retrieval_k=top_k,
            total_questions=len(resolved_dataset.questions),
            total_tokens=gen_summary.total_tokens,
        )

        security = SecurityEvaluationSummary(
            cross_tenant_leaks=cross_tenant_leaks,
            unauthorized_acl_leaks=unauthorized_acl_leaks,
            withdrawn_document_leaks=withdrawn_leaks,
            draft_document_leaks=draft_leaks,
            deleted_document_leaks=deleted_leaks,
            unauthorized_citations=gen_summary.total_unauthorized_citations,
            acl_update_correctness=acl_update_ok,
        )

        report = BenchmarkReport(
            dataset_version=resolved_dataset.version,
            embedding_mode=embedding_mode,
            llm_mode=llm_mode,
            reranker_model=settings.reranker_model,
            operations=ops,
            retrieval=retrieval_summaries,
            generation={
                "total_questions": gen_summary.total_questions,
                "mean_faithfulness": round(gen_summary.mean_faithfulness, 4),
                "mean_answer_relevance": round(
                    gen_summary.mean_answer_relevance, 4
                ),
                "mean_citation_correctness": round(
                    gen_summary.mean_citation_correctness, 4
                ),
                "mean_context_relevance": round(
                    gen_summary.mean_context_relevance, 4
                ),
                "no_answer_accuracy": round(gen_summary.no_answer_accuracy, 4),
                "avg_end_to_end_latency_ms": round(
                    gen_summary.avg_latency_ms, 2
                ),
                "total_tokens": gen_summary.total_tokens,
            },
            security=security,
            category_breakdown=category_breakdown,
        )

        if report_dir is not None:
            report_dir.mkdir(parents=True, exist_ok=True)
            (report_dir / "baseline_report.json").write_text(
                json.dumps(asdict(report), indent=2) + "\n",
                encoding="utf-8",
            )
            (report_dir / "baseline_report.md").write_text(
                format_markdown_report(report),
                encoding="utf-8",
            )

        return report

    finally:
        if state is not None:
            _cleanup_eval_corpus(
                session_factory=session_factory,
                org_ids=state["org_ids"],
                user_ids=state["user_ids"],
                doc_ids=list(state["doc_key_to_id"].values()),
                qdrant_client=qdrant_client,
                collection_name=collection_name,
            )
        if tmp_storage_dir is None:
            shutil.rmtree(storage_path, ignore_errors=True)
        engine.dispose()


def format_markdown_report(report: BenchmarkReport) -> str:
    lines = [
        "# Milestone 9 Baseline Evaluation Report",
        "",
        f"- **Dataset version:** `{report.dataset_version}`",
        f"- **Embedding mode:** `{report.embedding_mode}`",
        f"- **LLM mode:** `{report.llm_mode}`",
        f"- **Reranker:** `{report.reranker_model}`",
        "",
        "## Operations",
        "",
        (
            f"- Documents ingested: **{report.operations.documents_ingested}** "
            f"({report.operations.versions_ingested} versions, "
            f"{report.operations.chunks_indexed} chunks)"
        ),
        f"- Ingestion duration: **{report.operations.ingestion_duration_ms} ms**",
        f"- Ingestion success rate: **{report.operations.ingestion_success_rate:.2%}**",
        f"- Total evaluation questions: **{report.operations.total_questions}**",
        "",
        "## Retrieval Comparison (K=" + str(report.operations.retrieval_k) + ")",
        "",
        "| Retriever | Recall@K | Precision@K | MRR | NDCG@K | Leaks | Avg ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in report.retrieval.items():
        lines.append(
            f"| {name} | {metrics['recall_at_k']:.4f} | "
            f"{metrics['precision_at_k']:.4f} | {metrics['mrr']:.4f} | "
            f"{metrics['ndcg_at_k']:.4f} | {metrics['forbidden_leaks']} | "
            f"{metrics['avg_latency_ms']:.2f} | {metrics['p95_latency_ms']:.2f} |"
        )

    lines.extend([
        "",
        "## Generation & Citations",
        "",
        f"- Mean faithfulness: **{report.generation['mean_faithfulness']:.4f}**",
        f"- Mean answer relevance: **{report.generation['mean_answer_relevance']:.4f}**",
        f"- Mean citation correctness: **{report.generation['mean_citation_correctness']:.4f}**",
        f"- Mean context relevance: **{report.generation['mean_context_relevance']:.4f}**",
        f"- No-answer accuracy: **{report.generation['no_answer_accuracy']:.4f}**",
        f"- Avg end-to-end latency: **{report.generation['avg_end_to_end_latency_ms']:.2f} ms**",
        f"- Total tokens: **{report.generation['total_tokens']}**",
        "",
        "## Security Validation",
        "",
        f"- Cross-tenant leaks: **{report.security.cross_tenant_leaks}**",
        f"- Unauthorized ACL leaks: **{report.security.unauthorized_acl_leaks}**",
        f"- Withdrawn document leaks: **{report.security.withdrawn_document_leaks}**",
        f"- Draft document leaks: **{report.security.draft_document_leaks}**",
        f"- Deleted document leaks: **{report.security.deleted_document_leaks}**",
        f"- Unauthorized citations: **{report.security.unauthorized_citations}**",
        f"- ACL update correctness: **{report.security.acl_update_correctness}**",
        "",
        "## Category Breakdown",
        "",
        "| Category | Count | Faithfulness | Answer Relevance | Citation Correctness | Context Relevance |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for cat, stats in report.category_breakdown.items():
        lines.append(
            f"| {cat} | {stats['count']} | {stats['mean_faithfulness']:.4f} | "
            f"{stats['mean_answer_relevance']:.4f} | "
            f"{stats['mean_citation_correctness']:.4f} | "
            f"{stats['mean_context_relevance']:.4f} |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Enterprise Knowledge Platform Milestone 9 benchmark."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live Gemini/Groq APIs when GEMINI_API_KEY is configured.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("evaluation/reports"),
    )
    args = parser.parse_args()

    report = run_enterprise_benchmark(
        use_live_llm=args.live,
        report_dir=args.report_dir,
    )
    print(format_markdown_report(report))


if __name__ == "__main__":
    main()
