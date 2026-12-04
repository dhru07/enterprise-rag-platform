import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from qdrant_client import models


@dataclass(frozen=True)
class RetrievalFilters:
    """Tenant, ACL, publication lifecycle, and metadata retrieval filters."""

    organization_id: uuid.UUID
    allowed_document_ids: Sequence[uuid.UUID] | None = None
    document_ids: Sequence[uuid.UUID] | None = None
    file_types: Sequence[str] | None = None
    section_titles: Sequence[str] | None = None
    include_historical: bool = False
    as_of: datetime | None = None


def resolve_effective_document_ids(
    filters: RetrievalFilters,
) -> tuple[bool, list[uuid.UUID] | None]:
    """Resolve allowed and requested document IDs without ever widening ACLs.

    Returns (is_empty, effective_ids):
    - (True, []) means the caller is authorized for zero matching documents.
    - (False, None) means no per-document ID filter applies beyond org scope.
    - (False, [...]) means restrict retrieval to the returned document IDs.
    """
    if filters.allowed_document_ids is not None:
        allowed_set = set(filters.allowed_document_ids)
        if not allowed_set:
            return True, []
    else:
        allowed_set = None

    if filters.document_ids is not None:
        requested_set = set(filters.document_ids)
        if not requested_set:
            return True, []
    else:
        requested_set = None

    if allowed_set is not None and requested_set is not None:
        intersection = allowed_set & requested_set
        if not intersection:
            return True, []
        return False, sorted(intersection, key=str)

    if allowed_set is not None:
        return False, sorted(allowed_set, key=str)

    if requested_set is not None:
        return False, sorted(requested_set, key=str)

    return False, None


def has_empty_metadata_filter(filters: RetrievalFilters) -> bool:
    """Return True if an explicit metadata list filter is empty."""
    return (
        (filters.file_types is not None and len(filters.file_types) == 0)
        or (
            filters.section_titles is not None
            and len(filters.section_titles) == 0
        )
    )


def allowed_publication_statuses(filters: RetrievalFilters) -> list[str]:
    """Return permitted publication statuses (withdrawn/draft are never normal)."""
    if filters.include_historical or filters.as_of is not None:
        return ["published", "superseded"]
    return ["published"]


def parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed


def is_version_effective_at(
    effective_from: datetime | None,
    effective_to: datetime | None,
    as_of: datetime,
) -> bool:
    """Check whether a version's half-open [effective_from, effective_to) covers as_of."""
    normalized_as_of = (
        as_of.replace(tzinfo=UTC) if as_of.tzinfo is None else as_of
    )
    if effective_from is not None:
        start = (
            effective_from.replace(tzinfo=UTC)
            if effective_from.tzinfo is None
            else effective_from
        )
        if start > normalized_as_of:
            return False

    if effective_to is not None:
        end = (
            effective_to.replace(tzinfo=UTC)
            if effective_to.tzinfo is None
            else effective_to
        )
        if end <= normalized_as_of:
            return False

    return True


def build_qdrant_filter(filters: RetrievalFilters) -> models.Filter | None:
    """Build a tenant- and permission-enforcing Qdrant filter.

    Returns None when the caller has zero authorized documents or an empty
    filter list, allowing callers to short-circuit immediately.
    """
    is_empty, effective_doc_ids = resolve_effective_document_ids(filters)
    if is_empty or has_empty_metadata_filter(filters):
        return None

    conditions: list[models.Condition] = [
        models.FieldCondition(
            key="organization_id",
            match=models.MatchValue(value=str(filters.organization_id)),
        ),
        models.FieldCondition(
            key="document_status",
            match=models.MatchValue(value="active"),
        ),
        models.FieldCondition(
            key="publication_status",
            match=models.MatchAny(any=allowed_publication_statuses(filters)),
        ),
    ]

    if effective_doc_ids is not None:
        conditions.append(
            models.FieldCondition(
                key="document_id",
                match=models.MatchAny(
                    any=[str(doc_id) for doc_id in effective_doc_ids]
                ),
            )
        )

    if filters.file_types is not None:
        normalized_types = sorted({ft.lower().lstrip(".") for ft in filters.file_types})
        conditions.append(
            models.FieldCondition(
                key="file_type",
                match=models.MatchAny(any=normalized_types),
            )
        )

    if filters.section_titles is not None:
        conditions.append(
            models.FieldCondition(
                key="section_title",
                match=models.MatchAny(any=list(filters.section_titles)),
            )
        )

    return models.Filter(must=conditions)
