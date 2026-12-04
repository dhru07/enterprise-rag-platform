import uuid
from collections.abc import Collection, Generator
from pathlib import Path
from typing import Annotated

import redis
from fastapi import Depends, Header, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.audit import record_audit_event
from app.auth.permissions import (
    InsufficientRoleError,
    TenantAccessDeniedError,
    require_org_role,
    resolve_org_membership,
)
from app.auth.rate_limiter import (
    RateLimiter,
    RedisRateLimiter,
    build_rate_limit_key,
)
from app.cache import QueryCache, RedisQueryCache
from app.core.config import get_settings
from app.core.security import TokenError, decode_token
from app.database.models.membership import OrganizationMembership
from app.database.models.user import User
from app.database.postgres import SessionLocal
from app.generation import (
    FallbackLLMClient,
    GeminiLLMClient,
    GroqLLMClient,
    LLMClient,
)
from app.ingestion.embeddings import EmbeddingClient, GeminiEmbeddingClient
from app.ingestion.storage import StorageBackend
from app.ingestion.storage_backends.local import LocalStorageBackend
from app.ingestion.vector_store import QdrantVectorStore, VectorStore
from app.observability import bind_log_context
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.reranker import FlashRankReranker, Reranker

_BEARER_SCHEME = HTTPBearer(auto_error=False)


def get_db_session() -> Generator[Session, None, None]:
    """Yield a clean SQLAlchemy session per FastAPI request."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def get_rate_limiter() -> RateLimiter:
    """Return a Redis-backed rate limiter configured from settings."""
    settings = get_settings()
    client = redis.Redis.from_url(settings.redis_url, decode_responses=False)
    return RedisRateLimiter(client)


def get_query_cache() -> QueryCache:
    """Return a Redis-backed tenant- and ACL-isolated query cache."""
    settings = get_settings()
    client = redis.Redis.from_url(settings.redis_url, decode_responses=False)
    return RedisQueryCache(client)


def get_storage_backend() -> StorageBackend:
    """Return configured document storage backend."""
    settings = get_settings()
    return LocalStorageBackend(root=Path(settings.storage_root_path))


def get_embedding_client() -> EmbeddingClient:
    """Return configured Gemini embedding client."""
    settings = get_settings()
    return GeminiEmbeddingClient(
        api_key=settings.gemini_api_key,
        model=settings.gemini_embedding_model,
        dimensions=settings.gemini_embedding_dimensions,
    )


def get_vector_store() -> VectorStore:
    """Return configured Qdrant vector store."""
    settings = get_settings()
    return QdrantVectorStore(
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection_name,
        dimensions=settings.gemini_embedding_dimensions,
    )


def get_reranker() -> Reranker:
    """Return configured FlashRank ONNX cross-encoder reranker."""
    settings = get_settings()
    return FlashRankReranker(
        model_name=settings.reranker_model,
        cache_dir=settings.reranker_cache_dir,
        max_length=settings.reranker_max_length,
    )


def get_context_builder() -> ContextBuilder:
    """Return configured token-budgeted ContextBuilder with relevance gate."""
    settings = get_settings()
    return ContextBuilder(
        max_context_tokens=settings.max_context_tokens,
        min_top_score=settings.min_rerank_top_score,
        min_chunk_score=settings.min_rerank_chunk_score,
    )


def get_llm_client() -> LLMClient:
    """Return Gemini primary + optional Groq fallback LLM client."""
    settings = get_settings()
    primary = GeminiLLMClient(
        api_key=settings.gemini_api_key,
        model=settings.gemini_llm_model,
    )
    fallback = (
        GroqLLMClient(
            api_key=settings.groq_api_key,
            model=settings.groq_llm_model,
        )
        if settings.groq_api_key
        else None
    )
    return FallbackLLMClient(primary=primary, fallback=fallback)


def get_current_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(_BEARER_SCHEME)
    ],
    session: Annotated[Session, Depends(get_db_session)],
) -> User:
    """Authenticate Bearer access JWT and return active User."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = decode_token(
            credentials.credentials,
            expected_type="access",
        )
    except TokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if session.in_transaction():
        user = session.scalar(select(User).where(User.id == payload.user_id))
        user_id_str = str(user.id) if user is not None else None
        user_is_active = bool(user.is_active) if user is not None else False
    else:
        with session.begin():
            user = session.scalar(select(User).where(User.id == payload.user_id))
            user_id_str = str(user.id) if user is not None else None
            user_is_active = bool(user.is_active) if user is not None else False
            if user is not None:
                session.expunge(user)

    if user is None or not user_is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user is inactive or missing.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    bind_log_context(user_id=user_id_str)
    return user


def require_platform_admin(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    """Require platform administrator privilege."""
    if not current_user.is_platform_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Platform administrator privileges required.",
        )
    return current_user


def require_org_membership(
    allowed_roles: Collection[str] | None = None,
):
    """FastAPI dependency enforcing tenant membership and optional RBAC roles."""

    def _dependency(
        request: Request,
        x_organization_id: Annotated[
            uuid.UUID, Header(..., alias="X-Organization-ID")
        ],
        current_user: Annotated[User, Depends(get_current_user)],
        session: Annotated[Session, Depends(get_db_session)],
    ) -> OrganizationMembership:
        ip_address = request.client.host if request.client else None
        actor_user_id = current_user.id
        try:
            def _check_membership() -> OrganizationMembership:
                if allowed_roles is None:
                    return resolve_org_membership(
                        session,
                        user_id=actor_user_id,
                        organization_id=x_organization_id,
                    )
                return require_org_role(
                    session,
                    user_id=actor_user_id,
                    organization_id=x_organization_id,
                    allowed_roles=allowed_roles,
                )

            if session.in_transaction():
                membership = _check_membership()
            else:
                with session.begin():
                    membership = _check_membership()
                    session.expunge(membership)
            bind_log_context(organization_id=str(x_organization_id))
            return membership
        except TenantAccessDeniedError as exc:
            record_audit_event(
                session,
                action="security.cross_tenant_denied",
                outcome="denied",
                organization_id=x_organization_id,
                actor_user_id=actor_user_id,
                ip_address=ip_address,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc
        except InsufficientRoleError as exc:
            record_audit_event(
                session,
                action="security.insufficient_role",
                outcome="denied",
                organization_id=x_organization_id,
                actor_user_id=actor_user_id,
                ip_address=ip_address,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc

    return _dependency


def enforce_rate_limit(
    *,
    scope: str,
    limit: int | None = None,
    window_seconds: int = 60,
):
    """FastAPI dependency enforcing tenant- and user-scoped rate limits."""

    def _dependency(
        request: Request,
        current_user: Annotated[User, Depends(get_current_user)],
        rate_limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
        x_organization_id: Annotated[
            uuid.UUID | None, Header(alias="X-Organization-ID")
        ] = None,
    ) -> None:
        settings = get_settings()
        resolved_limit = (
            limit if limit is not None else settings.rate_limit_requests_per_minute
        )
        ip_address = request.client.host if request.client else None
        key = build_rate_limit_key(
            scope=scope,
            organization_id=x_organization_id,
            user_id=current_user.id,
            identifier=ip_address,
        )
        result = rate_limiter.check_and_consume(
            key,
            limit=resolved_limit,
            window_seconds=window_seconds,
        )
        if not result.allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded.",
                headers={"Retry-After": str(result.retry_after_seconds)},
            )

    return _dependency
