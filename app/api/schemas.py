import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.auth.permissions import OrgRole, PermissionLevel
from app.generation.answer_service import AnswerStatus
from app.ingestion.chunking.schemas import ChunkingStrategy


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(..., min_length=1)


class UserResponse(BaseModel):
    id: uuid.UUID
    email: str
    is_active: bool
    is_platform_admin: bool
    created_at: datetime


class TokenResponse(BaseModel):
    user_id: uuid.UUID
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class CreateOrganizationRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=150)
    slug: str = Field(..., min_length=2, max_length=100, pattern=r"^[a-z0-9-]+$")


class OrganizationResponse(BaseModel):
    id: uuid.UUID
    name: str
    slug: str
    status: str
    role: str | None = None
    created_at: datetime


class MembershipUpsertRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    role: OrgRole
    status: Literal["active", "invited", "suspended"] = "active"


class MembershipResponse(BaseModel):
    id: uuid.UUID
    organization_id: uuid.UUID
    user_id: uuid.UUID
    role: str
    status: str


class CreateDocumentRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=255)
    visibility: Literal["organization", "restricted"] = "organization"


class UpdateDocumentStatusRequest(BaseModel):
    status: Literal["active", "archived", "deleted"]


class DocumentResponse(BaseModel):
    id: uuid.UUID
    organization_id: uuid.UUID
    title: str
    status: str
    visibility: str
    created_by: uuid.UUID
    created_at: datetime
    updated_at: datetime


class DocumentVersionResponse(BaseModel):
    id: uuid.UUID
    document_id: uuid.UUID
    version_number: int
    original_filename: str
    content_hash: str
    mime_type: str
    file_size_bytes: int
    processing_status: str
    publication_status: str
    effective_from: datetime | None
    effective_to: datetime | None
    published_at: datetime | None
    superseded_at: datetime | None
    created_at: datetime


class IngestionJobResponse(BaseModel):
    id: uuid.UUID
    document_version_id: uuid.UUID
    status: str
    attempts: int
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class DocumentUploadResponse(BaseModel):
    version: DocumentVersionResponse
    job: IngestionJobResponse


class ScheduleVersionRequest(BaseModel):
    effective_from: datetime
    effective_to: datetime | None = None


class DocumentPermissionRequest(BaseModel):
    user_id: uuid.UUID | None = None
    role: OrgRole | None = None
    permission: PermissionLevel = "read"


class DocumentPermissionResponse(BaseModel):
    id: uuid.UUID
    document_id: uuid.UUID
    user_id: uuid.UUID | None
    role: str | None
    permission: str
    granted_by: uuid.UUID
    created_at: datetime


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=50)
    document_ids: list[uuid.UUID] | None = None
    file_types: list[str] | None = None
    section_titles: list[str] | None = None
    include_historical: bool = False
    as_of: datetime | None = None


class SearchHitResponse(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_version_id: uuid.UUID
    version_number: int
    chunk_index: int
    document_title: str
    original_filename: str
    file_type: str
    page_start: int | None
    page_end: int | None
    section_title: str | None
    publication_status: str
    score: float
    retrieval_source: str
    content: str


class SearchResponse(BaseModel):
    query: str
    total_hits: int
    hits: list[SearchHitResponse]


class ConversationTurnSchema(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[ConversationTurnSchema] | None = None
    document_ids: list[uuid.UUID] | None = None
    file_types: list[str] | None = None
    section_titles: list[str] | None = None
    include_historical: bool = False
    as_of: datetime | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    chunking_strategy: ChunkingStrategy | None = None


class CitationResponse(BaseModel):
    citation_index: int
    organization_id: uuid.UUID
    document_id: uuid.UUID
    document_version_id: uuid.UUID
    version_number: int
    chunk_id: uuid.UUID
    chunk_index: int
    document_title: str
    original_filename: str
    page_start: int | None
    page_end: int | None
    section_title: str | None
    publication_status: str
    relevance_score: float
    excerpt: str


class AskResponse(BaseModel):
    question: str
    answer: str
    status: AnswerStatus
    answered: bool
    citations: list[CitationResponse]
    retrieved_count: int
    context_tokens: int
    refusal_reason: str | None
    provider: str | None
    model: str | None
    used_fallback: bool
    prompt_tokens: int | None
    completion_tokens: int | None


class AdminJobResponse(BaseModel):
    id: uuid.UUID
    document_version_id: uuid.UUID
    status: str
    attempts: int
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class AuditLogResponse(BaseModel):
    id: uuid.UUID
    organization_id: uuid.UUID | None
    actor_user_id: uuid.UUID | None
    action: str
    resource_type: str | None
    resource_id: uuid.UUID | None
    outcome: str
    details: dict[str, Any]
    ip_address: str | None
    created_at: datetime


class AdminHealthSummaryResponse(BaseModel):
    organizations_count: int
    users_count: int
    documents_count: int
    document_versions_count: int
    failed_jobs_count: int
    checks: dict[str, bool]
