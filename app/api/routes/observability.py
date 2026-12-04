from fastapi import APIRouter, HTTPException, Response, status

from app.core.config import get_settings
from app.observability import metrics

router = APIRouter(tags=["Observability"])


@router.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    """Expose Prometheus text-format metrics for scraping."""
    if not get_settings().metrics_enabled:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Metrics endpoint is disabled.",
        )
    payload, media_type = metrics.render_prometheus()
    return Response(content=payload, media_type=media_type)
