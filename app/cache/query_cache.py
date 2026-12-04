import hashlib
import json
import logging
import uuid
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from typing import Any, Protocol

import redis
from redis.exceptions import RedisError

from app.generation.answer_service import AnswerResult
from app.generation.prompts import ConversationTurn
from app.retrieval.context_builder import ContextCitation

logger = logging.getLogger(__name__)


def build_query_cache_key(
    *,
    organization_id: uuid.UUID,
    epoch: int,
    question: str,
    allowed_document_ids: Sequence[uuid.UUID] | None,
    document_ids: Sequence[uuid.UUID] | None,
    file_types: Sequence[str] | None,
    section_titles: Sequence[str] | None,
    include_historical: bool,
    as_of: datetime | None,
    top_k: int,
    history: Sequence[ConversationTurn] | None,
) -> str:
    """Build a deterministic tenant-, epoch-, and ACL-isolated cache key."""
    acl_canonical = (
        sorted(str(doc_id) for doc_id in allowed_document_ids)
        if allowed_document_ids is not None
        else ["*"]
    )
    acl_hash = hashlib.sha256(
        json.dumps(acl_canonical).encode("utf-8")
    ).hexdigest()[:16]

    query_payload = {
        "q": " ".join(question.strip().lower().split()),
        "doc_ids": (
            sorted(str(d) for d in document_ids)
            if document_ids is not None
            else None
        ),
        "file_types": sorted(file_types) if file_types is not None else None,
        "section_titles": (
            sorted(section_titles) if section_titles is not None else None
        ),
        "include_historical": include_historical,
        "as_of": as_of.isoformat() if as_of is not None else None,
        "top_k": top_k,
        "history": (
            [{"role": t.role, "content": t.content} for t in history]
            if history
            else []
        ),
    }
    query_hash = hashlib.sha256(
        json.dumps(query_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]

    return (
        f"rag:qa:org:{organization_id}:epoch:{epoch}:acl:{acl_hash}:{query_hash}"
    )


def _serialize_answer(result: AnswerResult) -> str:
    payload = asdict(result)
    for citation in payload["citations"]:
        citation["organization_id"] = str(citation["organization_id"])
        citation["document_id"] = str(citation["document_id"])
        citation["document_version_id"] = str(citation["document_version_id"])
        citation["chunk_id"] = str(citation["chunk_id"])
    return json.dumps(payload)


def _deserialize_answer(raw: str | bytes) -> AnswerResult:
    data: dict[str, Any] = json.loads(raw)
    citations = [
        ContextCitation(
            citation_index=int(item["citation_index"]),
            organization_id=uuid.UUID(item["organization_id"]),
            document_id=uuid.UUID(item["document_id"]),
            document_version_id=uuid.UUID(item["document_version_id"]),
            version_number=int(item["version_number"]),
            chunk_id=uuid.UUID(item["chunk_id"]),
            chunk_index=int(item["chunk_index"]),
            content_hash=str(item["content_hash"]),
            document_title=str(item["document_title"]),
            original_filename=str(item["original_filename"]),
            file_type=str(item["file_type"]),
            page_start=item["page_start"],
            page_end=item["page_end"],
            section_title=item["section_title"],
            publication_status=str(item["publication_status"]),
            relevance_score=float(item["relevance_score"]),
            excerpt=str(item["excerpt"]),
        )
        for item in data.get("citations", [])
    ]
    return AnswerResult(
        question=str(data["question"]),
        answer=str(data["answer"]),
        status=data["status"],
        answered=bool(data["answered"]),
        citations=citations,
        retrieved_count=int(data["retrieved_count"]),
        context_tokens=int(data["context_tokens"]),
        refusal_reason=data["refusal_reason"],
        provider=data["provider"],
        model=data["model"],
        used_fallback=bool(data["used_fallback"]),
        prompt_tokens=data["prompt_tokens"],
        completion_tokens=data["completion_tokens"],
    )


class QueryCache(Protocol):
    """Protocol for tenant- and ACL-isolated Q&A response caches."""

    def get_epoch(self, organization_id: uuid.UUID) -> int:
        ...

    def invalidate_organization(self, organization_id: uuid.UUID) -> int:
        ...

    def get_answer(self, cache_key: str) -> AnswerResult | None:
        ...

    def set_answer(
        self,
        cache_key: str,
        result: AnswerResult,
        *,
        ttl_seconds: int = 300,
    ) -> None:
        ...


class RedisQueryCache:
    """Redis-backed Q&A cache using O(1) per-tenant epoch invalidation."""

    def __init__(self, client: redis.Redis) -> None:
        self._client = client

    @staticmethod
    def _epoch_key(organization_id: uuid.UUID) -> str:
        return f"rag:epoch:org:{organization_id}"

    def get_epoch(self, organization_id: uuid.UUID) -> int:
        try:
            raw = self._client.get(self._epoch_key(organization_id))
            return int(raw) if raw is not None else 0
        except RedisError:
            logger.warning(
                "Redis unavailable while reading cache epoch.",
                extra={"organization_id": str(organization_id)},
            )
            return 0

    def invalidate_organization(self, organization_id: uuid.UUID) -> int:
        try:
            return int(self._client.incr(self._epoch_key(organization_id)))
        except RedisError:
            logger.warning(
                "Redis unavailable while invalidating organization cache.",
                extra={"organization_id": str(organization_id)},
            )
            return 0

    def get_answer(self, cache_key: str) -> AnswerResult | None:
        try:
            raw = self._client.get(cache_key)
            if raw is None:
                return None
            return _deserialize_answer(raw)
        except (RedisError, ValueError, KeyError):
            logger.warning(
                "Failed to read cached Q&A entry; treating as cache miss.",
                extra={"cache_key": cache_key},
            )
            return None

    def set_answer(
        self,
        cache_key: str,
        result: AnswerResult,
        *,
        ttl_seconds: int = 300,
    ) -> None:
        if ttl_seconds <= 0:
            return
        try:
            self._client.setex(cache_key, ttl_seconds, _serialize_answer(result))
        except RedisError:
            logger.warning(
                "Redis unavailable while storing Q&A cache entry.",
                extra={"cache_key": cache_key},
            )


class InMemoryQueryCache:
    """In-memory QueryCache implementation for isolated unit tests."""

    def __init__(self) -> None:
        self._epochs: dict[uuid.UUID, int] = {}
        self._entries: dict[str, str] = {}

    def get_epoch(self, organization_id: uuid.UUID) -> int:
        return self._epochs.get(organization_id, 0)

    def invalidate_organization(self, organization_id: uuid.UUID) -> int:
        next_epoch = self.get_epoch(organization_id) + 1
        self._epochs[organization_id] = next_epoch
        return next_epoch

    def get_answer(self, cache_key: str) -> AnswerResult | None:
        raw = self._entries.get(cache_key)
        return _deserialize_answer(raw) if raw is not None else None

    def set_answer(
        self,
        cache_key: str,
        result: AnswerResult,
        *,
        ttl_seconds: int = 300,
    ) -> None:
        del ttl_seconds
        self._entries[cache_key] = _serialize_answer(result)
