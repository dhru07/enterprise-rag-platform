import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.dependencies import get_db_session, require_platform_admin
from app.api.schemas import (
    AdminHealthSummaryResponse,
    AdminJobResponse,
    AuditLogResponse,
)
from app.database.models.audit_log import AuditLog
from app.database.models.document import Document
from app.database.models.document_version import DocumentVersion
from app.database.models.ingestion_job import IngestionJob
from app.database.models.organization import Organization
from app.database.models.user import User
from app.services.health_service import check_postgres, check_qdrant, check_redis

router = APIRouter(prefix="/admin", tags=["Admin"])


@router.get("/jobs", response_model=list[AdminJobResponse])
def list_ingestion_jobs(
    _: Annotated[User, Depends(require_platform_admin)],
    session: Annotated[Session, Depends(get_db_session)],
    status_filter: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[AdminJobResponse]:
    stmt = (
        select(IngestionJob)
        .order_by(IngestionJob.created_at.desc())
        .limit(limit)
    )
    if status_filter is not None:
        stmt = stmt.where(IngestionJob.status == status_filter)

    if session.in_transaction():
        jobs = list(session.scalars(stmt).all())
    else:
        with session.begin():
            jobs = list(session.scalars(stmt).all())

    return [
        AdminJobResponse(
            id=job.id,
            document_version_id=job.document_version_id,
            status=job.status,
            attempts=job.attempts,
            error_message=job.error_message,
            created_at=job.created_at,
            started_at=job.started_at,
            completed_at=job.completed_at,
        )
        for job in jobs
    ]


@router.get("/audit-logs", response_model=list[AuditLogResponse])
def list_audit_logs(
    _: Annotated[User, Depends(require_platform_admin)],
    session: Annotated[Session, Depends(get_db_session)],
    organization_id: Annotated[uuid.UUID | None, Query()] = None,
    action: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[AuditLogResponse]:
    stmt = select(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit)
    if organization_id is not None:
        stmt = stmt.where(AuditLog.organization_id == organization_id)
    if action is not None:
        stmt = stmt.where(AuditLog.action == action)

    if session.in_transaction():
        logs = list(session.scalars(stmt).all())
    else:
        with session.begin():
            logs = list(session.scalars(stmt).all())

    return [
        AuditLogResponse(
            id=log.id,
            organization_id=log.organization_id,
            actor_user_id=log.actor_user_id,
            action=log.action,
            resource_type=log.resource_type,
            resource_id=log.resource_id,
            outcome=log.outcome,
            details=log.details,
            ip_address=log.ip_address,
            created_at=log.created_at,
        )
        for log in logs
    ]


@router.get("/stats", response_model=AdminHealthSummaryResponse)
def platform_stats(
    _: Annotated[User, Depends(require_platform_admin)],
    session: Annotated[Session, Depends(get_db_session)],
) -> AdminHealthSummaryResponse:
    def _counts() -> tuple[int, int, int, int, int]:
        orgs = session.scalar(select(func.count(Organization.id))) or 0
        users = session.scalar(select(func.count(User.id))) or 0
        docs = session.scalar(select(func.count(Document.id))) or 0
        versions = session.scalar(select(func.count(DocumentVersion.id))) or 0
        failed_jobs = (
            session.scalar(
                select(func.count(IngestionJob.id)).where(
                    IngestionJob.status == "failed"
                )
            )
            or 0
        )
        return int(orgs), int(users), int(docs), int(versions), int(failed_jobs)

    if session.in_transaction():
        orgs, users, docs, versions, failed_jobs = _counts()
    else:
        with session.begin():
            orgs, users, docs, versions, failed_jobs = _counts()

    return AdminHealthSummaryResponse(
        organizations_count=orgs,
        users_count=users,
        documents_count=docs,
        document_versions_count=versions,
        failed_jobs_count=failed_jobs,
        checks={
            "postgres": check_postgres(),
            "redis": check_redis(),
            "qdrant": check_qdrant(),
        },
    )
