from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.services.health_service import (
    check_postgres,
    check_qdrant,
    check_redis,
)

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("/live")
def liveness():
    """Confirm that the API process is running."""
    return {
        "status": "alive",
        "application": get_settings().app_name,
    }


@router.get("/ready")
def readiness():
    """Check whether the API can reach its required infrastructure."""
    checks = {
        "postgres": check_postgres(),
        "redis": check_redis(),
        "qdrant": check_qdrant(),
    }

    all_healthy = all(checks.values())

    response = {
        "status": "ready" if all_healthy else "not_ready",
        "checks": checks,
    }

    return JSONResponse(
        status_code=200 if all_healthy else 503,
        content=response,
    )
