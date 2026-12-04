import httpx
import pytest

from app.main import app


@pytest.mark.asyncio
async def test_liveness_endpoint():
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health/live")

    assert response.status_code == 200
    assert response.json()["status"] == "alive"


@pytest.mark.asyncio
async def test_readiness_when_all_services_are_healthy(monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.health.check_postgres", lambda: True
    )
    monkeypatch.setattr(
        "app.api.routes.health.check_redis", lambda: True
    )
    monkeypatch.setattr(
        "app.api.routes.health.check_qdrant", lambda: True
    )

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert all(response.json()["checks"].values())


@pytest.mark.asyncio
async def test_readiness_when_a_service_is_unavailable(monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.health.check_postgres", lambda: False
    )
    monkeypatch.setattr(
        "app.api.routes.health.check_redis", lambda: True
    )
    monkeypatch.setattr(
        "app.api.routes.health.check_qdrant", lambda: True
    )

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert response.json()["checks"]["postgres"] is False