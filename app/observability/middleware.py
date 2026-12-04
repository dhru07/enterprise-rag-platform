import logging
import re
import time
import uuid

from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.observability.logging import bind_log_context, reset_log_context
from app.observability.metrics import metrics

logger = logging.getLogger(__name__)

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _extract_header(scope: Scope, name: bytes) -> str | None:
    target = name.lower()
    for header_name, header_value in scope.get("headers", []):
        if header_name.lower() == target:
            return header_value.decode("latin-1").strip() or None
    return None


def _resolve_request_id(scope: Scope) -> str:
    candidate = _extract_header(scope, b"x-request-id")
    if candidate and _REQUEST_ID_PATTERN.match(candidate):
        return candidate
    return uuid.uuid4().hex


def _resolve_route_path(scope: Scope) -> str:
    route = scope.get("route")
    route_path = getattr(route, "path", None)
    if isinstance(route_path, str):
        return route_path
    return "unmatched"


class ObservabilityMiddleware:
    """Pure ASGI middleware adding request correlation, JSON access logs, and metrics."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _resolve_request_id(scope)
        org_header = _extract_header(scope, b"x-organization-id")
        method = str(scope.get("method", "UNKNOWN"))
        started = time.perf_counter()
        status_code = 500
        response_started = False

        tokens = bind_log_context(
            request_id=request_id,
            organization_id=org_header,
        )

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message["status"])
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            duration_seconds = time.perf_counter() - started
            route_path = _resolve_route_path(scope)
            metrics.record_http_request(
                method=method,
                path=route_path,
                status_code=500,
                duration_seconds=duration_seconds,
            )
            logger.exception(
                "http.unhandled_exception",
                extra={
                    "method": method,
                    "path": route_path,
                    "duration_ms": round(duration_seconds * 1000, 2),
                },
            )
            if not response_started:
                error_response = JSONResponse(
                    status_code=500,
                    content={
                        "detail": "Internal server error",
                        "request_id": request_id,
                    },
                    headers={"X-Request-ID": request_id},
                )
                await error_response(scope, receive, send)
            else:
                raise
        else:
            duration_seconds = time.perf_counter() - started
            route_path = _resolve_route_path(scope)
            metrics.record_http_request(
                method=method,
                path=route_path,
                status_code=status_code,
                duration_seconds=duration_seconds,
            )
            logger.info(
                "http.request",
                extra={
                    "method": method,
                    "path": route_path,
                    "status_code": status_code,
                    "duration_ms": round(duration_seconds * 1000, 2),
                },
            )
        finally:
            reset_log_context(tokens)
