import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user, get_db_session
from app.api.schemas import (
    CreateOrganizationRequest,
    MembershipResponse,
    MembershipUpsertRequest,
    OrganizationResponse,
)
from app.auth import InsufficientRoleError, TenantAccessDeniedError
from app.database.models.user import User
from app.services.organization_service import (
    DuplicateOrganizationSlugError,
    TargetUserNotFoundError,
    create_organization,
    list_user_organizations,
    upsert_organization_membership,
)

router = APIRouter(prefix="/organizations", tags=["Organizations"])


@router.post(
    "",
    response_model=OrganizationResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_org(
    payload: CreateOrganizationRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> OrganizationResponse:
    try:
        org, membership = create_organization(
            session,
            name=payload.name,
            slug=payload.slug,
            owner_user_id=current_user.id,
        )
    except DuplicateOrganizationSlugError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return OrganizationResponse(
        id=org.id,
        name=org.name,
        slug=org.slug,
        status=org.status,
        role=membership.role,
        created_at=org.created_at,
    )


@router.get("", response_model=list[OrganizationResponse])
def list_orgs(
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> list[OrganizationResponse]:
    rows = list_user_organizations(session, user_id=current_user.id)
    return [
        OrganizationResponse(
            id=org.id,
            name=org.name,
            slug=org.slug,
            status=org.status,
            role=membership.role,
            created_at=org.created_at,
        )
        for org, membership in rows
    ]


@router.post(
    "/{organization_id}/memberships",
    response_model=MembershipResponse,
)
def upsert_membership(
    organization_id: uuid.UUID,
    payload: MembershipUpsertRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db_session)],
) -> MembershipResponse:
    try:
        membership = upsert_organization_membership(
            session,
            organization_id=organization_id,
            actor_user_id=current_user.id,
            target_email=payload.email,
            role=payload.role,
            status=payload.status,
        )
    except (TenantAccessDeniedError, InsufficientRoleError) as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except TargetUserNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return MembershipResponse(
        id=membership.id,
        organization_id=membership.organization_id,
        user_id=membership.user_id,
        role=membership.role,
        status=membership.status,
    )
