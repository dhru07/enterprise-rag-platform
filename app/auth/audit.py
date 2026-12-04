import uuid
from typing import Any, Literal

from sqlalchemy.orm import Session

from app.database.models.audit_log import AuditLog

AuditOutcome = Literal["success", "denied", "failure"]


def record_audit_event(
    session: Session,
    *,
    action: str,
    outcome: AuditOutcome,
    organization_id: uuid.UUID | None = None,
    actor_user_id: uuid.UUID | None = None,
    resource_type: str | None = None,
    resource_id: uuid.UUID | None = None,
    details: dict[str, Any] | None = None,
    ip_address: str | None = None,
) -> AuditLog:
    """Persist an audit log entry inside the active or a new transaction."""
    event = AuditLog(
        organization_id=organization_id,
        actor_user_id=actor_user_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        outcome=outcome,
        details=dict(details) if details else {},
        ip_address=ip_address,
    )

    if session.in_transaction():
        session.add(event)
        session.flush()
        return event

    with session.begin():
        session.add(event)
        session.flush()
    return event
