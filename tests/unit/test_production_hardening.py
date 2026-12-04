import httpx
import pytest
from pydantic import ValidationError

from app.core.config import DEFAULT_DEV_JWT_SECRET, Settings
from app.main import app, create_app


def test_production_settings_rejects_default_or_short_jwt_secret() -> None:
    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        Settings(
            _env_file=None,
            app_env="production",
            jwt_secret_key=DEFAULT_DEV_JWT_SECRET,
        )

    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        Settings(_env_file=None, app_env="staging", jwt_secret_key="too-short")


def test_production_settings_accepts_strong_jwt_and_parses_cors() -> None:
    settings = Settings(
        _env_file=None,
        app_env="production",
        jwt_secret_key="a-very-strong-production-secret-at-least-32-chars",
        cors_allowed_origins="https://app.acme.test, https://admin.acme.test",
    )
    assert settings.cors_allowed_origins == [
        "https://app.acme.test",
        "https://admin.acme.test",
    ]
    assert settings.is_docs_enabled is False

    json_settings = Settings(
        _env_file=None,
        app_env="production",
        jwt_secret_key="a-very-strong-production-secret-at-least-32-chars",
        cors_allowed_origins='["https://portal.acme.test"]',
        docs_enabled=True,
    )
    assert json_settings.cors_allowed_origins == ["https://portal.acme.test"]
    assert json_settings.is_docs_enabled is True


@pytest.mark.asyncio
async def test_security_headers_are_attached_on_responses() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        res = await client.get("/health/live")
        assert res.status_code == 200
        assert res.headers["x-content-type-options"] == "nosniff"
        assert res.headers["x-frame-options"] == "DENY"
        assert (
            res.headers["referrer-policy"]
            == "strict-origin-when-cross-origin"
        )
        assert "geolocation=()" in res.headers["permissions-policy"]


@pytest.mark.asyncio
async def test_create_app_disables_docs_and_configures_cors_in_production() -> None:
    prod_settings = Settings(
        _env_file=None,
        app_env="production",
        jwt_secret_key="prod-secret-key-with-more-than-32-characters",
        cors_allowed_origins="https://app.acme.test",
    )
    prod_app = create_app(prod_settings)

    transport = httpx.ASGITransport(app=prod_app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        docs_res = await client.get("/docs")
        assert docs_res.status_code == 404
        openapi_res = await client.get("/openapi.json")
        assert openapi_res.status_code == 404

        preflight = await client.options(
            "/health/live",
            headers={
                "Origin": "https://app.acme.test",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert preflight.status_code == 200
        assert (
            preflight.headers["access-control-allow-origin"]
            == "https://app.acme.test"
        )
