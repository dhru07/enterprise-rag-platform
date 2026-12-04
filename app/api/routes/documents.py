import io
import uuid
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from app.api.dependencies import (
    get_current_user,
    get_db_session,
    get_embedding_client,
    get_query_cache,
    get_storage_backend,
    get_vector_store,
    require_org_membership,
)
from app.api.schemas import (
    CreateDocumentRequest,
    DocumentPermissionRequest,
    DocumentPermissionResponse,
    DocumentResponse,
    DocumentUploadResponse,
    DocumentVersionResponse,
    IngestionJobResponse,
    ScheduleVersionRequest,
    UpdateDocumentStatusRequest,
)
from app.auth import (
    KNOWLEDGE_MANAGEMENT_ROLES,
    DocumentAccessDeniedError,
    OrgRole,
    TenantAccessDeniedError,
    grant_document_permission,
    revoke_document_permission,
)
from app.cache import QueryCache
from app.core.config import get_settings
from app.database.models.document import Document
from app.database.models.document_version import DocumentVersion
from app.database.models.ingestion_job import IngestionJob
from app.database.models.membership import OrganizationMembership
from app.database.models.user import User
from app.ingestion.embeddings import EmbeddingClient
from app.ingestion.pipeline import create_ingestion_upload, ingest_document
from app.ingestion.storage import StorageBackend
from app.ingestion.validation import MAX_FILE_SIZE_BYTES, FileValidationError
from app.ingestion.vector_store import VectorStore
from app.services.document_management_service import (
    DocumentNotFoundInTenantError,
    assert_version_belongs_to_tenant,
    create_document,
    get_accessible_document,
    get_ingestion_job_for_tenant,
    list_accessible_documents,
    list_document_versions_for_user,
    update_document_status,
)
from app.services.document_publication_service import (
    DocumentVersionNotFoundError,
    EffectiveDateConflictError,
    InvalidPublicationStateError,
    publish_document_version,
    schedule_document_version,
    withdraw_document_version,
)
from app.services.document_version_service import (
    DocumentNotActiveError,
    DocumentNotFoundError,
    DuplicateDocumentVersionError,
)
from app.workers import process_ingestion_job_task

router = APIRouter(prefix="/documents", tags=["Documents"])

_ORG_MEMBER_DEP = require_org_membership()
_KM_DEP = require_org_membership(KNOWLEDGE_MANAGEMENT_ROLES)


def _to_doc_response(doc: Document) -> DocumentResponse:
    return DocumentResponse(
        id=doc.id,
        organization_id=doc.organization_id,
        title=doc.title,
        status=doc.status,
        visibility=doc.visibility,
        created_by=doc.created_by,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


def _to_version_response(version: DocumentVersion) -> DocumentVersionResponse:
    return DocumentVersionResponse(
        id=version.id,
        document_id=version.document_id,
        version_number=version.version_number,
        original_filename=version.original_filename,
        content_hash=version.content_hash,
        mime_type=version.mime_type,
        file_size_bytes=version.file_size_bytes,
        processing_status=version.processing_status,
        publication_status=version.publication_status,
        effective_from=version.effective_from,
        effective_to=version.effective_to,
        published_at=version.published_at,
        superseded_at=version.superseded_at,
        created_at=version.created_at,
    )


def _to_job_response(job: IngestionJob) -> IngestionJobResponse:
    return IngestionJobResponse(
        id=job.id,
        document_version_id=job.document_version_id,
        status=job.status,
        attempts=job.attempts,
        error_message=job.error_message,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
    )


async def _read_bounded_upload(upload: UploadFile) -> io.BytesIO:
    """Stream upload in chunks and reject files exceeding MAX_FILE_SIZE_BYTES."""
    buffer = io.BytesIO()
    total = 0
    chunk_size = 1024 * 1024

    while chunk := await upload.read(chunk_size):
        total += len(chunk)
        if total > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="File exceeds the maximum allowed size of 25 MB.",
            )
        buffer.write(chunk)

    buffer.seek(0)
    return buffer


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_doc(
    payload: CreateDocumentRequest,
    membership: Annotated[OrganizationMembership, Depends(_KM_DEP)],
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> DocumentResponse:
    doc = create_document(
        session,
        organization_id=membership.organization_id,
        created_by=current_user.id,
        title=payload.title,
        visibility=payload.visibility,
    )
    return _to_doc_response(doc)


@router.get("", response_model=list[DocumentResponse])
def list_docs(
    membership: Annotated[OrganizationMembership, Depends(_ORG_MEMBER_DEP)],
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> list[DocumentResponse]:
    docs = list_accessible_documents(
        session,
        organization_id=membership.organization_id,
        user_id=current_user.id,
    )
    return [_to_doc_response(doc) for doc in docs]


@router.get("/{document_id}", response_model=DocumentResponse)
def get_doc(
    document_id: uuid.UUID,
    membership: Annotated[OrganizationMembership, Depends(_ORG_MEMBER_DEP)],
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> DocumentResponse:
    try:
        doc = get_accessible_document(
            session,
            organization_id=membership.organization_id,
            user_id=current_user.id,
            document_id=document_id,
        )
    except DocumentAccessDeniedError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except DocumentNotFoundInTenantError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return _to_doc_response(doc)


@router.patch("/{document_id}/status", response_model=DocumentResponse)
def patch_doc_status(
    document_id: uuid.UUID,
    payload: UpdateDocumentStatusRequest,
    membership: Annotated[OrganizationMembership, Depends(_KM_DEP)],
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    query_cache: Annotated[QueryCache, Depends(get_query_cache)],
) -> DocumentResponse:
    try:
        doc = update_document_status(
            session,
            organization_id=membership.organization_id,
            actor_user_id=current_user.id,
            document_id=document_id,
            new_status=payload.status,
            vector_store=vector_store,
        )
    except DocumentNotFoundInTenantError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    query_cache.invalidate_organization(membership.organization_id)
    return _to_doc_response(doc)


@router.post(
    "/{document_id}/versions",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_version(
    document_id: uuid.UUID,
    response: Response,
    file: Annotated[UploadFile, File(...)],
    membership: Annotated[OrganizationMembership, Depends(_KM_DEP)],
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    storage: Annotated[StorageBackend, Depends(get_storage_backend)],
    embedding_client: Annotated[EmbeddingClient, Depends(get_embedding_client)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    async_ingest: Annotated[bool | None, Query()] = None,
) -> DocumentUploadResponse:
    stream = await _read_bounded_upload(file)
    filename = file.filename or ""
    use_async = (
        async_ingest
        if async_ingest is not None
        else get_settings().ingestion_async_enabled
    )

    try:
        if use_async:
            version, job = create_ingestion_upload(
                session,
                storage=storage,
                organization_id=membership.organization_id,
                document_id=document_id,
                uploaded_by=current_user.id,
                filename=filename,
                file=stream,
            )
            process_ingestion_job_task.delay(
                str(job.id),
                str(membership.organization_id),
            )
            response.status_code = status.HTTP_202_ACCEPTED
            return DocumentUploadResponse(
                version=_to_version_response(version),
                job=_to_job_response(job),
            )

        result = ingest_document(
            session,
            storage=storage,
            organization_id=membership.organization_id,
            document_id=document_id,
            uploaded_by=current_user.id,
            filename=filename,
            file=stream,
            embedding_client=embedding_client,
            vector_store=vector_store,
        )
    except FileValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (DocumentNotActiveError, DuplicateDocumentVersionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return DocumentUploadResponse(
        version=_to_version_response(result.version),
        job=_to_job_response(result.job),
    )


@router.get("/{document_id}/versions", response_model=list[DocumentVersionResponse])
def list_versions(
    document_id: uuid.UUID,
    membership: Annotated[OrganizationMembership, Depends(_ORG_MEMBER_DEP)],
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> list[DocumentVersionResponse]:
    try:
        versions = list_document_versions_for_user(
            session,
            organization_id=membership.organization_id,
            user_id=current_user.id,
            document_id=document_id,
        )
    except DocumentAccessDeniedError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    return [_to_version_response(v) for v in versions]


@router.post(
    "/versions/{version_id}/publish",
    response_model=DocumentVersionResponse,
)
def publish_version(
    version_id: uuid.UUID,
    membership: Annotated[OrganizationMembership, Depends(_KM_DEP)],
    session: Annotated[Session, Depends(get_db_session)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    query_cache: Annotated[QueryCache, Depends(get_query_cache)],
) -> DocumentVersionResponse:
    try:
        assert_version_belongs_to_tenant(
            session,
            organization_id=membership.organization_id,
            version_id=version_id,
        )
        version = publish_document_version(
            session,
            version_id,
            vector_store=vector_store,
        )
    except (DocumentNotFoundInTenantError, DocumentVersionNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (InvalidPublicationStateError, EffectiveDateConflictError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    query_cache.invalidate_organization(membership.organization_id)
    return _to_version_response(version)


@router.post(
    "/versions/{version_id}/schedule",
    response_model=DocumentVersionResponse,
)
def schedule_version(
    version_id: uuid.UUID,
    payload: ScheduleVersionRequest,
    membership: Annotated[OrganizationMembership, Depends(_KM_DEP)],
    session: Annotated[Session, Depends(get_db_session)],
) -> DocumentVersionResponse:
    try:
        assert_version_belongs_to_tenant(
            session,
            organization_id=membership.organization_id,
            version_id=version_id,
        )
        version = schedule_document_version(
            session,
            version_id,
            effective_from=payload.effective_from,
            effective_to=payload.effective_to,
        )
    except (DocumentNotFoundInTenantError, DocumentVersionNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (InvalidPublicationStateError, EffectiveDateConflictError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return _to_version_response(version)


@router.post(
    "/versions/{version_id}/withdraw",
    response_model=DocumentVersionResponse,
)
def withdraw_version(
    version_id: uuid.UUID,
    membership: Annotated[OrganizationMembership, Depends(_KM_DEP)],
    session: Annotated[Session, Depends(get_db_session)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    query_cache: Annotated[QueryCache, Depends(get_query_cache)],
) -> DocumentVersionResponse:
    try:
        assert_version_belongs_to_tenant(
            session,
            organization_id=membership.organization_id,
            version_id=version_id,
        )
        version = withdraw_document_version(
            session,
            version_id,
            vector_store=vector_store,
        )
    except (DocumentNotFoundInTenantError, DocumentVersionNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except InvalidPublicationStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    query_cache.invalidate_organization(membership.organization_id)
    return _to_version_response(version)


@router.get("/jobs/{job_id}", response_model=IngestionJobResponse)
def get_job_status(
    job_id: uuid.UUID,
    membership: Annotated[OrganizationMembership, Depends(_ORG_MEMBER_DEP)],
    session: Annotated[Session, Depends(get_db_session)],
) -> IngestionJobResponse:
    try:
        job = get_ingestion_job_for_tenant(
            session,
            organization_id=membership.organization_id,
            job_id=job_id,
        )
    except DocumentNotFoundInTenantError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return _to_job_response(job)


@router.post(
    "/{document_id}/permissions",
    response_model=DocumentPermissionResponse,
    status_code=status.HTTP_201_CREATED,
)
def grant_permission(
    document_id: uuid.UUID,
    payload: DocumentPermissionRequest,
    membership: Annotated[OrganizationMembership, Depends(_KM_DEP)],
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    query_cache: Annotated[QueryCache, Depends(get_query_cache)],
) -> DocumentPermissionResponse:
    try:
        grant = grant_document_permission(
            session,
            organization_id=membership.organization_id,
            document_id=document_id,
            granted_by=current_user.id,
            user_id=payload.user_id,
            role=payload.role,
            permission=payload.permission,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (DocumentAccessDeniedError, TenantAccessDeniedError) as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc

    query_cache.invalidate_organization(membership.organization_id)
    return DocumentPermissionResponse(
        id=grant.id,
        document_id=grant.document_id,
        user_id=grant.user_id,
        role=grant.role,
        permission=grant.permission,
        granted_by=grant.granted_by,
        created_at=grant.created_at,
    )


@router.delete("/{document_id}/permissions")
def revoke_permission(
    document_id: uuid.UUID,
    membership: Annotated[OrganizationMembership, Depends(_KM_DEP)],
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
    query_cache: Annotated[QueryCache, Depends(get_query_cache)],
    user_id: Annotated[uuid.UUID | None, Query()] = None,
    role: Annotated[OrgRole | None, Query()] = None,
) -> dict[str, bool]:
    try:
        deleted = revoke_document_permission(
            session,
            organization_id=membership.organization_id,
            document_id=document_id,
            revoked_by=current_user.id,
            user_id=user_id,
            role=role,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except DocumentAccessDeniedError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc

    if deleted:
        query_cache.invalidate_organization(membership.organization_id)
    return {"revoked": deleted}
