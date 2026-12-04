import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.auth.rate_limiter import InMemoryRateLimiter, build_rate_limit_key
from app.core.security import (
    InvalidTokenError,
    TokenExpiredError,
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)


def test_argon2_password_hashing_and_verification():
    first_hash = hash_password("StrongPass!2026")
    second_hash = hash_password("StrongPass!2026")

    assert first_hash != "StrongPass!2026"
    assert first_hash != second_hash
    assert verify_password("StrongPass!2026", first_hash) is True
    assert verify_password("WrongPass!2026", first_hash) is False
    assert verify_password("", first_hash) is False


def test_jwt_access_and_refresh_tokens_roundtrip_and_validation():
    user_id = uuid.uuid4()
    secret = "unit-test-secret-key-at-least-32-bytes"

    access = create_access_token(
        user_id=user_id,
        is_platform_admin=True,
        secret_key=secret,
    )
    refresh = create_refresh_token(
        user_id=user_id,
        is_platform_admin=True,
        secret_key=secret,
    )

    decoded_access = decode_token(
        access,
        expected_type="access",
        secret_key=secret,
    )
    assert decoded_access.user_id == user_id
    assert decoded_access.token_type == "access"
    assert decoded_access.is_platform_admin is True

    # Refresh token cannot be used as an access token.
    with pytest.raises(InvalidTokenError, match="Expected access token"):
        decode_token(refresh, expected_type="access", secret_key=secret)

    # Tampered token is rejected.
    with pytest.raises(InvalidTokenError):
        decode_token(access + "tamper", expected_type="access", secret_key=secret)

    # Expired token is rejected.
    expired = create_access_token(
        user_id=user_id,
        expires_minutes=1,
        secret_key=secret,
        now=datetime.now(UTC) - timedelta(minutes=5),
    )
    with pytest.raises(TokenExpiredError):
        decode_token(expired, expected_type="access", secret_key=secret)


def test_in_memory_rate_limiter_enforces_tenant_isolated_quotas():
    limiter = InMemoryRateLimiter()
    org_a = uuid.uuid4()
    org_b = uuid.uuid4()
    user_id = uuid.uuid4()

    key_a = build_rate_limit_key(
        scope="ask",
        organization_id=org_a,
        user_id=user_id,
    )
    key_b = build_rate_limit_key(
        scope="ask",
        organization_id=org_b,
        user_id=user_id,
    )

    assert limiter.check_and_consume(key_a, limit=2, window_seconds=60).allowed is True
    assert limiter.check_and_consume(key_a, limit=2, window_seconds=60).allowed is True
    blocked = limiter.check_and_consume(key_a, limit=2, window_seconds=60)
    assert blocked.allowed is False
    assert blocked.remaining == 0
    assert blocked.retry_after_seconds >= 1

    # Tenant B's quota remains unaffected.
    other_org = limiter.check_and_consume(key_b, limit=2, window_seconds=60)
    assert other_org.allowed is True
    assert other_org.remaining == 1
