import json
import logging

import httpx
import pytest
from fastapi import FastAPI

from app.main import app
from app.observability import (
    JsonLogFormatter,
    MetricsRegistry,
    ObservabilityMiddleware,
    bind_log_context,
    get_request_id,
    reset_log_context,
)


def test_json_log_formatter_includes_correlation_and_redacts_secrets() -> None:
    formatter = JsonLogFormatter()
    tokens = bind_log_context(
        request_id="req-abc-123",
        organization_id="org-1",
        user_id="user-2",
        task_id="task-3",
    )
    try:
        assert get_request_id() == "req-abc-123"
        record = logging.LogRecord(
            name="app.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=30,
            msg="hello %s",
            args=("world",),
            exc_info=None,
        )
        record.duration_ms = 14.2
        record.api_key = "super-secret-key"
        record.access_token = "jwt-secret"

        parsed = json.loads(formatter.format(record))
        assert parsed["level"] == "INFO"
        assert parsed["logger"] == "app.test"
        assert parsed["message"] == "hello world"
        assert parsed["request_id"] == "req-abc-123"
        assert parsed["organization_id"] == "org-1"
        assert parsed["user_id"] == "user-2"
        assert parsed["task_id"] == "task-3"
        assert parsed["context"]["duration_ms"] == 14.2
        assert parsed["context"]["api_key"] == "[REDACTED]"
        assert parsed["context"]["access_token"] == "[REDACTED]"
    finally:
        reset_log_context(tokens)

    assert get_request_id() is None


def test_metrics_registry_records_and_renders_prometheus() -> None:
    registry = MetricsRegistry()
    registry.record_http_request(
        method="POST",
        path="/ask",
        status_code=200,
        duration_seconds=0.125,
    )
    registry.record_qa_result(
        status="answered",
        cache_hit=False,
        used_fallback=False,
        provider="gemini",
        prompt_tokens=150,
        completion_tokens=40,
        duration_seconds=0.25,
    )
    # Cache hits should not double-count LLM tokens.
    registry.record_qa_result(
        status="answered",
        cache_hit=True,
        used_fallback=False,
        provider="gemini",
        prompt_tokens=150,
        completion_tokens=40,
        duration_seconds=0.01,
    )
    registry.record_search(hit_count=3, duration_seconds=0.04)
    registry.record_ingestion_job(status="completed", duration_seconds=0.8)
    registry.record_scheduled_activations(2)

    body_bytes, media_type = registry.render_prometheus()
    text = body_bytes.decode("utf-8")

    assert "text/plain" in media_type
    assert (
        'ekp_http_requests_total{method="POST",path="/ask",status_code="200"} 1.0'
        in text
    )
    assert (
        'ekp_qa_tokens_total{provider="gemini",token_type="prompt"} 150.0'
        in text
    )
    assert 'ekp_search_requests_total{outcome="hits"} 1.0' in text
    assert 'ekp_ingestion_jobs_total{status="completed"} 1.0' in text
    assert "ekp_scheduled_activations_total 2.0" in text


@pytest.mark.asyncio
async def test_observability_middleware_propagates_request_id_and_handles_500() -> None:
    mini_app = FastAPI()
    mini_app.add_middleware(ObservabilityMiddleware)

    @mini_app.get("/ok")
    def ok_route() -> dict[str, str | None]:
        return {"request_id": get_request_id()}

    @mini_app.get("/boom")
    def boom_route() -> dict[str, str]:
        raise RuntimeError("unexpected failure")

    transport = httpx.ASGITransport(app=mini_app, raise_app_exceptions=False)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        res_generated = await client.get("/ok")
        assert res_generated.status_code == 200
        req_id = res_generated.headers.get("X-Request-ID")
        assert req_id is not None
        assert res_generated.json()["request_id"] == req_id

        res_propagated = await client.get(
            "/ok",
            headers={"X-Request-ID": "trace-42"},
        )
        assert res_propagated.status_code == 200
        assert res_propagated.headers["X-Request-ID"] == "trace-42"
        assert res_propagated.json()["request_id"] == "trace-42"

        res_boom = await client.get(
            "/boom",
            headers={"X-Request-ID": "trace-500"},
        )
        assert res_boom.status_code == 500
        assert res_boom.headers["X-Request-ID"] == "trace-500"
        assert res_boom.json() == {
            "detail": "Internal server error",
            "request_id": "trace-500",
        }


@pytest.mark.asyncio
async def test_metrics_endpoint_exposes_prometheus_text() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        live_res = await client.get("/health/live")
        assert live_res.status_code == 200
        assert "X-Request-ID" in live_res.headers

        metrics_res = await client.get("/metrics")
        assert metrics_res.status_code == 200
        assert "text/plain" in metrics_res.headers["content-type"]
        assert "ekp_http_requests_total" in metrics_res.text
