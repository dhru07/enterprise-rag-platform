import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

import jwt
from pwdlib import PasswordHash

from app.core.config import get_settings

TokenType = Literal["access", "refresh"]

_PASSWORD_HASH = PasswordHash.recommended()


class TokenError(Exception):
    """Base exception for JWT encoding and validation failures."""


class TokenExpiredError(TokenError):
    """Raised when a JWT has expired."""


class InvalidTokenError(TokenError):
    """Raised when a JWT is malformed, tampered, or wrong type."""


@dataclass(frozen=True)
class TokenPayload:
    """Validated claims decoded from an application JWT."""

    user_id: uuid.UUID
    token_type: TokenType
    jti: str
    issued_at: datetime
    expires_at: datetime
    is_platform_admin: bool = False


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    if not password:
        raise ValueError("Password must not be empty.")
    return _PASSWORD_HASH.hash(password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2id hash."""
    if not plain_password or not password_hash:
        return False
    return _PASSWORD_HASH.verify(plain_password, password_hash)


def _resolve_jwt_settings(
    *,
    secret_key: str | None,
    algorithm: str | None,
) -> tuple[str, str]:
    settings = get_settings()
    resolved_secret = secret_key or settings.jwt_secret_key
    resolved_algo = algorithm or settings.jwt_algorithm
    if not resolved_secret or len(resolved_secret) < 16:
        raise TokenError("JWT secret key must be at least 16 characters.")
    if (
        settings.app_env.lower() == "production"
        and resolved_secret.startswith("dev-only-insecure")
    ):
        raise TokenError(
            "Default development JWT_SECRET_KEY cannot be used in production."
        )
    return resolved_secret, resolved_algo


def _create_token(
    *,
    user_id: uuid.UUID,
    token_type: TokenType,
    expires_delta: timedelta,
    is_platform_admin: bool = False,
    secret_key: str | None = None,
    algorithm: str | None = None,
    now: datetime | None = None,
) -> str:
    resolved_secret, resolved_algo = _resolve_jwt_settings(
        secret_key=secret_key,
        algorithm=algorithm,
    )
    issued_at = now or datetime.now(UTC)
    expires_at = issued_at + expires_delta

    payload = {
        "sub": str(user_id),
        "token_type": token_type,
        "jti": uuid.uuid4().hex,
        "iat": int(issued_at.timestamp()),
        "exp": int(expires_at.timestamp()),
        "is_platform_admin": is_platform_admin,
    }
    return jwt.encode(payload, resolved_secret, algorithm=resolved_algo)


def create_access_token(
    *,
    user_id: uuid.UUID,
    is_platform_admin: bool = False,
    expires_minutes: int | None = None,
    secret_key: str | None = None,
    algorithm: str | None = None,
    now: datetime | None = None,
) -> str:
    settings = get_settings()
    ttl = (
        expires_minutes
        if expires_minutes is not None
        else settings.jwt_access_token_expire_minutes
    )
    return _create_token(
        user_id=user_id,
        token_type="access",
        expires_delta=timedelta(minutes=ttl),
        is_platform_admin=is_platform_admin,
        secret_key=secret_key,
        algorithm=algorithm,
        now=now,
    )


def create_refresh_token(
    *,
    user_id: uuid.UUID,
    is_platform_admin: bool = False,
    expires_days: int | None = None,
    secret_key: str | None = None,
    algorithm: str | None = None,
    now: datetime | None = None,
) -> str:
    settings = get_settings()
    ttl = (
        expires_days
        if expires_days is not None
        else settings.jwt_refresh_token_expire_days
    )
    return _create_token(
        user_id=user_id,
        token_type="refresh",
        expires_delta=timedelta(days=ttl),
        is_platform_admin=is_platform_admin,
        secret_key=secret_key,
        algorithm=algorithm,
        now=now,
    )


def decode_token(
    token: str,
    *,
    expected_type: TokenType | None = None,
    secret_key: str | None = None,
    algorithm: str | None = None,
) -> TokenPayload:
    """Decode and validate an application JWT."""
    if not token or not token.strip():
        raise InvalidTokenError("Token is required.")

    resolved_secret, resolved_algo = _resolve_jwt_settings(
        secret_key=secret_key,
        algorithm=algorithm,
    )

    try:
        claims = jwt.decode(
            token,
            resolved_secret,
            algorithms=[resolved_algo],
            options={"require": ["sub", "exp", "iat", "jti", "token_type"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise TokenExpiredError("Token has expired.") from exc
    except jwt.PyJWTError as exc:
        raise InvalidTokenError(f"Invalid token: {exc}") from exc

    token_type = claims.get("token_type")
    if token_type not in {"access", "refresh"}:
        raise InvalidTokenError("Invalid token type claim.")
    if expected_type is not None and token_type != expected_type:
        raise InvalidTokenError(
            f"Expected {expected_type} token, received {token_type}."
        )

    try:
        user_id = uuid.UUID(str(claims["sub"]))
    except ValueError as exc:
        raise InvalidTokenError("Invalid subject UUID in token.") from exc

    return TokenPayload(
        user_id=user_id,
        token_type=token_type,
        jti=str(claims["jti"]),
        issued_at=datetime.fromtimestamp(int(claims["iat"]), tz=UTC),
        expires_at=datetime.fromtimestamp(int(claims["exp"]), tz=UTC),
        is_platform_admin=bool(claims.get("is_platform_admin", False)),
    )
