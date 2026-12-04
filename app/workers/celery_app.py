from celery import Celery

from app.core.config import get_settings
from app.observability import configure_logging


def create_celery_app() -> Celery:
    """Create and configure the Celery application for background ingestion."""
    settings = get_settings()
    configure_logging(level=settings.log_level, log_format=settings.log_format)
    broker_url = settings.celery_broker_url or settings.redis_url
    result_backend = settings.celery_result_backend or settings.redis_url

    celery_app = Celery(
        "enterprise_knowledge_platform",
        broker=broker_url,
        backend=result_backend,
        include=["app.workers.tasks"],
    )

    celery_app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        timezone="UTC",
        enable_utc=True,
        worker_hijack_root_logger=False,
        task_acks_late=True,
        worker_prefetch_multiplier=1,
        task_reject_on_worker_lost=True,
        task_always_eager=settings.celery_task_always_eager,
        task_eager_propagates=True,
        beat_schedule={
            "activate-scheduled-versions-every-minute": {
                "task": "app.workers.tasks.activate_scheduled_versions_task",
                "schedule": 60.0,
            },
            "recover-stale-ingestion-jobs-every-5-minutes": {
                "task": "app.workers.tasks.recover_stale_ingestion_jobs_task",
                "schedule": 300.0,
            },
        },
    )

    return celery_app


celery_app = create_celery_app()
