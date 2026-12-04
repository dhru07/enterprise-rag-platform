import contextvars
import json
import logging
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

_request_id_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id",
    default=None,
)
_organization_id_ctx: contextvars.ContextVar[str | None] = (
    contextvars.ContextVar("organization_id", default=None)
)
_user_id_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "user_id",
    default=None,
)
_task_id_ctx: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "task_id",
    default=None,
)

_STANDARD_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)

_SENSITIVE_KEY_MARKERS = (
    "password",
    "secret",
    "token",
    "authorization",
    "api_key",
)


@dataclass(frozen=True)
class ObservabilityContextTokens:
    """Tokens for cleanly resetting request/task logging contextvars."""

    request_id: contextvars.Token[str | None]
    organization_id: contextvars.Token[str | None]
    user_id: contextvars.Token[str | None]
    task_id: contextvars.Token[str | None]


def get_request_id() -> str | None:
    """Return the active request correlation ID if set."""
    return _request_id_ctx.get()


def bind_log_context(
    *,
    request_id: str | None = None,
    organization_id: str | None = None,
    user_id: str | None = None,
    task_id: str | None = None,
) -> ObservabilityContextTokens:
    """Bind request or worker correlation identifiers to the current context."""
    return ObservabilityContextTokens(
        request_id=_request_id_ctx.set(
            request_id if request_id is not None else _request_id_ctx.get()
        ),
        organization_id=_organization_id_ctx.set(
            organization_id
            if organization_id is not None
            else _organization_id_ctx.get()
        ),
        user_id=_user_id_ctx.set(
            user_id if user_id is not None else _user_id_ctx.get()
        ),
        task_id=_task_id_ctx.set(
            task_id if task_id is not None else _task_id_ctx.get()
        ),
    )


def reset_log_context(tokens: ObservabilityContextTokens) -> None:
    """Restore previous logging contextvars after request or task completion."""
    _request_id_ctx.reset(tokens.request_id)
    _organization_id_ctx.reset(tokens.organization_id)
    _user_id_ctx.reset(tokens.user_id)
    _task_id_ctx.reset(tokens.task_id)


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(marker in lowered for marker in _SENSITIVE_KEY_MARKERS)


class JsonLogFormatter(logging.Formatter):
    """Single-line structured JSON formatter with correlation metadata."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=UTC
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        if (request_id := _request_id_ctx.get()) is not None:
            payload["request_id"] = request_id
        if (organization_id := _organization_id_ctx.get()) is not None:
            payload["organization_id"] = organization_id
        if (user_id := _user_id_ctx.get()) is not None:
            payload["user_id"] = user_id
        if (task_id := _task_id_ctx.get()) is not None:
            payload["task_id"] = task_id

        extras: dict[str, Any] = {}
        for key, value in record.__dict__.items():
            if key in _STANDARD_RECORD_ATTRS or key.startswith("_"):
                continue
            if _is_sensitive_key(key):
                extras[key] = "[REDACTED]"
            else:
                extras[key] = value
        if extras:
            payload["context"] = extras

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def configure_logging(
    *,
    level: str = "INFO",
    log_format: str = "json",
) -> None:
    """Configure root Python logging with JSON or human-readable output."""
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(resolved_level)

    formatter: logging.Formatter
    if log_format.lower() == "json":
        formatter = JsonLogFormatter()
    else:
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s [%(name)s] %(message)s"
        )

    if root_logger.handlers:
        for handler in root_logger.handlers:
            handler.setLevel(resolved_level)
            handler.setFormatter(formatter)
    else:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(resolved_level)
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)
