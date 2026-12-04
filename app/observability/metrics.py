from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)


class MetricsRegistry:
    """Thread-safe Prometheus telemetry registry for API, Q&A, and workers."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.http_requests_total = Counter(
            "ekp_http_requests_total",
            "Total HTTP requests served by method, route template, and status.",
            ["method", "path", "status_code"],
            registry=self.registry,
        )
        self.http_request_duration_seconds = Histogram(
            "ekp_http_request_duration_seconds",
            "HTTP request latency in seconds.",
            ["method", "path"],
            registry=self.registry,
        )

        self.qa_requests_total = Counter(
            "ekp_qa_requests_total",
            "Total Q&A requests by outcome, cache hit, and fallback usage.",
            ["status", "cache_hit", "used_fallback"],
            registry=self.registry,
        )
        self.qa_tokens_total = Counter(
            "ekp_qa_tokens_total",
            "Total LLM tokens consumed by provider and token type.",
            ["provider", "token_type"],
            registry=self.registry,
        )
        self.qa_duration_seconds = Histogram(
            "ekp_qa_duration_seconds",
            "End-to-end Q&A latency in seconds.",
            ["cache_hit"],
            registry=self.registry,
        )

        self.search_requests_total = Counter(
            "ekp_search_requests_total",
            "Total hybrid search requests by result presence.",
            ["outcome"],
            registry=self.registry,
        )
        self.search_duration_seconds = Histogram(
            "ekp_search_duration_seconds",
            "Hybrid search latency in seconds.",
            registry=self.registry,
        )

        self.ingestion_jobs_total = Counter(
            "ekp_ingestion_jobs_total",
            "Total background ingestion job outcomes.",
            ["status"],
            registry=self.registry,
        )
        self.ingestion_job_duration_seconds = Histogram(
            "ekp_ingestion_job_duration_seconds",
            "Ingestion job processing duration in seconds.",
            ["status"],
            registry=self.registry,
        )
        self.scheduled_activations_total = Counter(
            "ekp_scheduled_activations_total",
            "Total scheduled document versions promoted to published.",
            registry=self.registry,
        )

    def record_http_request(
        self,
        *,
        method: str,
        path: str,
        status_code: int,
        duration_seconds: float,
    ) -> None:
        self.http_requests_total.labels(
            method=method,
            path=path,
            status_code=str(status_code),
        ).inc()
        self.http_request_duration_seconds.labels(
            method=method,
            path=path,
        ).observe(max(0.0, duration_seconds))

    def record_qa_result(
        self,
        *,
        status: str,
        cache_hit: bool,
        used_fallback: bool,
        provider: str | None,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        duration_seconds: float,
    ) -> None:
        cache_label = str(cache_hit).lower()
        self.qa_requests_total.labels(
            status=status,
            cache_hit=cache_label,
            used_fallback=str(used_fallback).lower(),
        ).inc()
        self.qa_duration_seconds.labels(cache_hit=cache_label).observe(
            max(0.0, duration_seconds)
        )
        if not cache_hit and provider:
            if prompt_tokens and prompt_tokens > 0:
                self.qa_tokens_total.labels(
                    provider=provider,
                    token_type="prompt",
                ).inc(prompt_tokens)
            if completion_tokens and completion_tokens > 0:
                self.qa_tokens_total.labels(
                    provider=provider,
                    token_type="completion",
                ).inc(completion_tokens)

    def record_search(
        self,
        *,
        hit_count: int,
        duration_seconds: float,
    ) -> None:
        outcome = "hits" if hit_count > 0 else "empty"
        self.search_requests_total.labels(outcome=outcome).inc()
        self.search_duration_seconds.observe(max(0.0, duration_seconds))

    def record_ingestion_job(
        self,
        *,
        status: str,
        duration_seconds: float | None = None,
    ) -> None:
        self.ingestion_jobs_total.labels(status=status).inc()
        if duration_seconds is not None:
            self.ingestion_job_duration_seconds.labels(status=status).observe(
                max(0.0, duration_seconds)
            )

    def record_scheduled_activations(self, count: int) -> None:
        if count > 0:
            self.scheduled_activations_total.inc(count)

    def render_prometheus(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST


metrics = MetricsRegistry()
