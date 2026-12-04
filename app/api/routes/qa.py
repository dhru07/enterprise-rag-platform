import time
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.api.dependencies import (
    enforce_rate_limit,
    get_context_builder,
    get_current_user,
    get_db_session,
    get_embedding_client,
    get_llm_client,
    get_query_cache,
    get_reranker,
    get_vector_store,
    require_org_membership,
)
from app.api.schemas import (
    AskRequest,
    AskResponse,
    CitationResponse,
    SearchHitResponse,
    SearchRequest,
    SearchResponse,
)
from app.auth import record_audit_event, resolve_allowed_document_ids
from app.cache import QueryCache, build_query_cache_key
from app.core.config import get_settings
from app.database.models.membership import OrganizationMembership
from app.database.models.user import User
from app.generation import AnswerService, ConversationTurn, LLMClient
from app.ingestion.embeddings import EmbeddingClient
from app.ingestion.vector_store import QdrantVectorStore
from app.observability import metrics
from app.retrieval import (
    ContextBuilder,
    DenseRetriever,
    HybridRetriever,
    Reranker,
    RetrievalFilters,
    SparseBM25Retriever,
)

router = APIRouter(tags=["Search & Q&A"])

_ORG_MEMBER_DEP = require_org_membership()
_SEARCH_LIMIT_DEP = enforce_rate_limit(scope="search")
_ASK_LIMIT_DEP = enforce_rate_limit(scope="ask")


@router.post("/search", response_model=SearchResponse)
def search_knowledge(
    request: Request,
    payload: SearchRequest,
    membership: Annotated[OrganizationMembership, Depends(_ORG_MEMBER_DEP)],
    _: Annotated[None, Depends(_SEARCH_LIMIT_DEP)],
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    embedding_client: Annotated[EmbeddingClient, Depends(get_embedding_client)],
    vector_store: Annotated[QdrantVectorStore, Depends(get_vector_store)],
) -> SearchResponse:
    started = time.perf_counter()
    allowed_ids = resolve_allowed_document_ids(
        session,
        user_id=current_user.id,
        organization_id=membership.organization_id,
    )
    filters = RetrievalFilters(
        organization_id=membership.organization_id,
        allowed_document_ids=allowed_ids,
        document_ids=payload.document_ids,
        file_types=payload.file_types,
        section_titles=payload.section_titles,
        include_historical=payload.include_historical,
        as_of=payload.as_of,
    )

    hybrid = HybridRetriever(
        dense_retriever=DenseRetriever(
            embedding_client=embedding_client,
            vector_store=vector_store,
        ),
        sparse_retriever=SparseBM25Retriever(session=session),
    )
    hits = hybrid.retrieve(
        payload.query,
        filters=filters,
        top_k=payload.top_k,
    )
    metrics.record_search(
        hit_count=len(hits),
        duration_seconds=time.perf_counter() - started,
    )

    ip_address = request.client.host if request.client else None
    record_audit_event(
        session,
        action="retrieval.search",
        outcome="success",
        organization_id=membership.organization_id,
        actor_user_id=current_user.id,
        details={"hit_count": len(hits)},
        ip_address=ip_address,
    )

    return SearchResponse(
        query=payload.query,
        total_hits=len(hits),
        hits=[
            SearchHitResponse(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                document_version_id=hit.document_version_id,
                version_number=hit.version_number,
                chunk_index=hit.chunk_index,
                document_title=hit.document_title,
                original_filename=hit.original_filename,
                file_type=hit.file_type,
                page_start=hit.page_start,
                page_end=hit.page_end,
                section_title=hit.section_title,
                publication_status=hit.publication_status,
                score=hit.score,
                retrieval_source=hit.retrieval_source,
                content=hit.content,
            )
            for hit in hits
        ],
    )


@router.post("/ask", response_model=AskResponse)
def ask_question(
    request: Request,
    payload: AskRequest,
    membership: Annotated[OrganizationMembership, Depends(_ORG_MEMBER_DEP)],
    _: Annotated[None, Depends(_ASK_LIMIT_DEP)],
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    embedding_client: Annotated[EmbeddingClient, Depends(get_embedding_client)],
    vector_store: Annotated[QdrantVectorStore, Depends(get_vector_store)],
    reranker: Annotated[Reranker, Depends(get_reranker)],
    context_builder: Annotated[ContextBuilder, Depends(get_context_builder)],
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
    query_cache: Annotated[QueryCache, Depends(get_query_cache)],
) -> AskResponse:
    started = time.perf_counter()
    allowed_ids = resolve_allowed_document_ids(
        session,
        user_id=current_user.id,
        organization_id=membership.organization_id,
    )
    history = (
        [
            ConversationTurn(role=turn.role, content=turn.content)
            for turn in payload.history
        ]
        if payload.history
        else None
    )

    epoch = query_cache.get_epoch(membership.organization_id)
    cache_key = build_query_cache_key(
        organization_id=membership.organization_id,
        epoch=epoch,
        question=payload.question,
        allowed_document_ids=allowed_ids,
        document_ids=payload.document_ids,
        file_types=payload.file_types,
        section_titles=payload.section_titles,
        include_historical=payload.include_historical,
        as_of=payload.as_of,
        top_k=payload.top_k,
        history=history,
    )
    cached_result = query_cache.get_answer(cache_key)
    cache_hit = cached_result is not None

    if cached_result is not None:
        result = cached_result
    else:
        filters = RetrievalFilters(
            organization_id=membership.organization_id,
            allowed_document_ids=allowed_ids,
            document_ids=payload.document_ids,
            file_types=payload.file_types,
            section_titles=payload.section_titles,
            include_historical=payload.include_historical,
            as_of=payload.as_of,
        )

        hybrid = HybridRetriever(
            dense_retriever=DenseRetriever(
                embedding_client=embedding_client,
                vector_store=vector_store,
            ),
            sparse_retriever=SparseBM25Retriever(session=session),
        )
        answer_service = AnswerService(
            retriever=hybrid,
            reranker=reranker,
            context_builder=context_builder,
            llm_client=llm_client,
            rerank_top_k=payload.top_k,
        )
        result = answer_service.answer(
            question=payload.question,
            filters=filters,
            history=history,
        )
        settings = get_settings()
        query_cache.set_answer(
            cache_key,
            result,
            ttl_seconds=settings.query_cache_ttl_seconds,
        )

    ip_address = request.client.host if request.client else None
    metrics.record_qa_result(
        status=result.status,
        cache_hit=cache_hit,
        used_fallback=result.used_fallback,
        provider=result.provider,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        duration_seconds=time.perf_counter() - started,
    )
    record_audit_event(
        session,
        action="qa.ask",
        outcome="success",
        organization_id=membership.organization_id,
        actor_user_id=current_user.id,
        details={
            "status": result.status,
            "answered": result.answered,
            "citation_count": len(result.citations),
            "used_fallback": result.used_fallback,
            "cache_hit": cache_hit,
        },
        ip_address=ip_address,
    )

    return AskResponse(
        question=result.question,
        answer=result.answer,
        status=result.status,
        answered=result.answered,
        citations=[
            CitationResponse(
                citation_index=c.citation_index,
                organization_id=c.organization_id,
                document_id=c.document_id,
                document_version_id=c.document_version_id,
                version_number=c.version_number,
                chunk_id=c.chunk_id,
                chunk_index=c.chunk_index,
                document_title=c.document_title,
                original_filename=c.original_filename,
                page_start=c.page_start,
                page_end=c.page_end,
                section_title=c.section_title,
                publication_status=c.publication_status,
                relevance_score=c.relevance_score,
                excerpt=c.excerpt,
            )
            for c in result.citations
        ],
        retrieved_count=result.retrieved_count,
        context_tokens=result.context_tokens,
        refusal_reason=result.refusal_reason,
        provider=result.provider,
        model=result.model,
        used_fallback=result.used_fallback,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
    )
