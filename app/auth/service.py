import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth.audit import record_audit_event
from app.core.security import (
    TokenError,
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.database.models.user import User


class AuthServiceError(Exception):
    """Base exception for authentication service errors."""


class DuplicateEmailError(AuthServiceError):
    """Raised when registering an email that already exists."""


class InvalidCredentialsError(AuthServiceError):
    """Raised when email/password authentication fails."""


class InactiveUserError(AuthServiceError):
    """Raised when an inactive user attempts to authenticate."""


class InvalidPasswordError(AuthServiceError):
    """Raised when a password violates minimum security requirements."""


@dataclass(frozen=True)
class AuthenticatedTokens:
    """Issued JWT token pair for an authenticated user."""

    user_id: uuid.UUID
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


def _normalize_email(email: str) -> str:
    normalized = email.strip().lower()
    if not normalized or "@" not in normalized:
        raise InvalidCredentialsError("A valid email address is required.")
    return normalized


def register_user(
    session: Session,
    *,
    email: str,
    password: str,
    is_platform_admin: bool = False,
) -> User:
    """Create a new active user with an Argon2id password hash."""
    normalized_email = _normalize_email(email)
    if len(password) < 8:
        raise InvalidPasswordError(
            "Password must be at least 8 characters long."
        )

    def _create() -> User:
        existing = session.scalar(
            select(User.id).where(User.email == normalized_email)
        )
        if existing is not None:
            raise DuplicateEmailError(
                f"Email '{normalized_email}' is already registered."
            )

        user = User(
            email=normalized_email,
            password_hash=hash_password(password),
            is_active=True,
            is_platform_admin=is_platform_admin,
        )
        session.add(user)
        session.flush()

        record_audit_event(
            session,
            action="auth.user_registered",
            outcome="success",
            actor_user_id=user.id,
            resource_type="user",
            resource_id=user.id,
            details={"is_platform_admin": is_platform_admin},
        )
        return user

    if session.in_transaction():
        return _create()
    with session.begin():
        return _create()


def authenticate_user(
    session: Session,
    *,
    email: str,
    password: str,
    ip_address: str | None = None,
) -> AuthenticatedTokens:
    """Verify user credentials, record an audit event, and issue JWTs."""
    normalized_email = _normalize_email(email)

    def _auth() -> tuple[AuthenticatedTokens | None, Exception | None]:
        user = session.scalar(
            select(User).where(User.email == normalized_email)
        )
        if user is None or not verify_password(password, user.password_hash):
            record_audit_event(
                session,
                action="auth.login_failed",
                outcome="denied",
                actor_user_id=user.id if user is not None else None,
                resource_type="user",
                resource_id=user.id if user is not None else None,
                details={"reason": "invalid_credentials"},
                ip_address=ip_address,
            )
            return None, InvalidCredentialsError("Invalid email or password.")

        if not user.is_active:
            record_audit_event(
                session,
                action="auth.login_failed",
                outcome="denied",
                actor_user_id=user.id,
                resource_type="user",
                resource_id=user.id,
                details={"reason": "inactive_user"},
                ip_address=ip_address,
            )
            return None, InactiveUserError("User account is inactive.")

        record_audit_event(
            session,
            action="auth.login_success",
            outcome="success",
            actor_user_id=user.id,
            resource_type="user",
            resource_id=user.id,
            ip_address=ip_address,
        )

        return (
            AuthenticatedTokens(
                user_id=user.id,
                access_token=create_access_token(
                    user_id=user.id,
                    is_platform_admin=user.is_platform_admin,
                ),
                refresh_token=create_refresh_token(
                    user_id=user.id,
                    is_platform_admin=user.is_platform_admin,
                ),
            ),
            None,
        )

    if session.in_transaction():
        tokens, error = _auth()
    else:
        with session.begin():
            tokens, error = _auth()

    if error is not None:
        raise error
    assert tokens is not None
    return tokens


def refresh_user_tokens(
    session: Session,
    *,
    refresh_token: str,
) -> AuthenticatedTokens:
    """Validate a refresh JWT and issue a rotated access + refresh pair."""
    try:
        payload = decode_token(refresh_token, expected_type="refresh")
    except TokenError as exc:
        raise InvalidCredentialsError(str(exc)) from exc

    def _lookup() -> User | None:
        return session.scalar(select(User).where(User.id == payload.user_id))

    if session.in_transaction():
        user = _lookup()
    else:
        with session.begin():
            user = _lookup()

    if user is None:
        raise InvalidCredentialsError("User no longer exists.")
    if not user.is_active:
        raise InactiveUserError("User account is inactive.")

    return AuthenticatedTokens(
        user_id=user.id,
        access_token=create_access_token(
            user_id=user.id,
            is_platform_admin=user.is_platform_admin,
        ),
        refresh_token=create_refresh_token(
            user_id=user.id,
            is_platform_admin=user.is_platform_admin,
        ),
    )
