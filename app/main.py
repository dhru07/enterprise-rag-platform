from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes.admin import router as admin_router
from app.api.routes.auth import router as auth_router
from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.api.routes.observability import router as observability_router
from app.api.routes.organizations import router as organizations_router
from app.api.routes.qa import router as qa_router
from app.api.routes.ui import UI_STATIC_DIR
from app.api.routes.ui import router as ui_router
from app.core.config import Settings, get_settings
from app.core.middleware import SecurityHeadersMiddleware
from app.observability import ObservabilityMiddleware, configure_logging


def create_app(app_settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved = app_settings or get_settings()
    configure_logging(
        level=resolved.log_level,
        log_format=resolved.log_format,
    )

    docs_url = "/docs" if resolved.is_docs_enabled else None
    redoc_url = "/redoc" if resolved.is_docs_enabled else None
    openapi_url = "/openapi.json" if resolved.is_docs_enabled else None

    application = FastAPI(
        title=resolved.app_name,
        version="0.1.0",
        description=(
            "A multi-tenant enterprise knowledge platform "
            "for permission-aware document search and grounded answers."
        ),
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
    )

    if resolved.cors_allowed_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=resolved.cors_allowed_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=[
                "Authorization",
                "Content-Type",
                "X-Organization-ID",
                "X-Request-ID",
            ],
        )

    application.add_middleware(SecurityHeadersMiddleware)
    application.add_middleware(ObservabilityMiddleware)

    application.include_router(health_router)
    application.include_router(observability_router)
    application.include_router(ui_router)
    application.mount(
        "/ui/static",
        StaticFiles(directory=str(UI_STATIC_DIR)),
        name="ui-static",
    )
    application.include_router(auth_router)
    application.include_router(organizations_router)
    application.include_router(documents_router)
    application.include_router(qa_router)
    application.include_router(admin_router)

    @application.get("/", tags=["Root"])
    def root():
        return {
            "application": resolved.app_name,
            "environment": resolved.app_env,
            "message": "API is running",
        }

    return application


app = create_app()
