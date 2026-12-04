import threading
import time
import uuid
from dataclasses import dataclass
from typing import Protocol

import redis


@dataclass(frozen=True)
class RateLimitResult:
    """Outcome of checking and consuming one request from a rate-limit bucket."""

    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int


class RateLimiter(Protocol):
    """Protocol for tenant-isolated request rate limiters."""

    def check_and_consume(
        self,
        key: str,
        *,
        limit: int,
        window_seconds: int = 60,
    ) -> RateLimitResult:
        """Consume one request unit and report remaining quota."""
        ...


def build_rate_limit_key(
    *,
    scope: str,
    organization_id: uuid.UUID | None = None,
    user_id: uuid.UUID | None = None,
    identifier: str | None = None,
) -> str:
    """Build a tenant- and user-isolated rate-limit key."""
    if organization_id is not None and user_id is not None:
        return f"ratelimit:org:{organization_id}:user:{user_id}:{scope}"
    if organization_id is not None:
        return f"ratelimit:org:{organization_id}:{scope}"
    if user_id is not None:
        return f"ratelimit:user:{user_id}:{scope}"
    return f"ratelimit:ident:{identifier or 'anonymous'}:{scope}"


_REDIS_FIXED_WINDOW_SCRIPT = """
local current = redis.call("INCR", KEYS[1])
if current == 1 then
    redis.call("EXPIRE", KEYS[1], ARGV[1])
end
local ttl = redis.call("TTL", KEYS[1])
return {current, ttl}
"""


class RedisRateLimiter:
    """Atomic Redis fixed-window rate limiter."""

    def __init__(self, client: redis.Redis) -> None:
        self._client = client

    def check_and_consume(
        self,
        key: str,
        *,
        limit: int,
        window_seconds: int = 60,
    ) -> RateLimitResult:
        if limit <= 0 or window_seconds <= 0:
            raise ValueError("limit and window_seconds must be positive.")

        count, ttl = self._client.eval(
            _REDIS_FIXED_WINDOW_SCRIPT,
            1,
            key,
            window_seconds,
        )
        count_int = int(count)
        ttl_int = max(1, int(ttl)) if int(ttl) > 0 else window_seconds

        allowed = count_int <= limit
        remaining = max(0, limit - count_int)
        retry_after = 0 if allowed else ttl_int

        return RateLimitResult(
            allowed=allowed,
            limit=limit,
            remaining=remaining,
            retry_after_seconds=retry_after,
        )


class InMemoryRateLimiter:
    """Thread-safe in-memory fixed-window rate limiter for tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[int, float]] = {}

    def check_and_consume(
        self,
        key: str,
        *,
        limit: int,
        window_seconds: int = 60,
    ) -> RateLimitResult:
        if limit <= 0 or window_seconds <= 0:
            raise ValueError("limit and window_seconds must be positive.")

        now = time.monotonic()
        with self._lock:
            entry = self._buckets.get(key)
            if entry is None or now >= entry[1]:
                expires_at = now + window_seconds
                count = 1
            else:
                count = entry[0] + 1
                expires_at = entry[1]
            self._buckets[key] = (count, expires_at)

        allowed = count <= limit
        remaining = max(0, limit - count)
        retry_after = 0 if allowed else max(1, int(expires_at - now) + 1)

        return RateLimitResult(
            allowed=allowed,
            limit=limit,
            remaining=remaining,
            retry_after_seconds=retry_after,
        )
