# Enterprise Knowledge Intelligence Platform — Full Technical Documentation

This document is the complete, end-to-end engineering reference for the **Enterprise Knowledge Intelligence Platform** (`enterprise-rag-platform`).

---

## Table of Contents

1. [System Overview & Architecture](#1-system-overview--architecture)
2. [Configuration & Security Core](#2-configuration--security-core)
3. [PostgreSQL Data Model & Migrations](#3-postgresql-data-model--migrations)
4. [Authentication, Multi-Tenant RBAC, ACLs & Rate Limiting](#4-authentication-multi-tenant-rbac-acls--rate-limiting)
5. [Document Ingestion, Chunking & Indexing Pipeline](#5-document-ingestion-chunking--indexing-pipeline)
6. [Temporal Document Publication Lifecycle](#6-temporal-document-publication-lifecycle)
7. [Hybrid Retrieval, Reranking & Context Assembly](#7-hybrid-retrieval-reranking--context-assembly)
8. [Grounded Answer Generation & Citation Verification](#8-grounded-answer-generation--citation-verification)
9. [Tenant- & ACL-Isolated Redis Query Cache](#9-tenant---acl-isolated-redis-query-cache)
10. [Celery Background Workers & Automated Recovery](#10-celery-background-workers--automated-recovery)
11. [FastAPI API Reference & Web Console](#11-fastapi-api-reference--web-console)
12. [Observability, Telemetry & Structured Logging](#12-observability-telemetry--structured-logging)
13. [Evaluation Harness & Baseline Results](#13-evaluation-harness--baseline-results)
14. [Docker Deployment, CI/CD & Production Operations](#14-docker-deployment-cicd--production-operations)

---

## 1. System Overview & Architecture

The platform is built as a modular monolith in Python (`>=3.12`) designed for multi-tenant enterprise knowledge retrieval and citation-grounded question answering.

```mermaid
flowchart LR
    Client["Client / Web Console (/ui)"] --> API["FastAPI API (ekp-api:8000)"]
    API --> PG["PostgreSQL 16.16"]
    API --> Redis["Redis 8.10.3"]
    API --> Qdrant["Qdrant v1.20.2"]
    API --> Storage["Shared Storage Volume (/app/storage)"]
    API -->|"async_ingest=true"| Broker["Celery Broker (Redis)"]
    Broker --> Worker["Celery Worker (ekp-worker)"]
    Beat["Celery Beat (ekp-beat)"] -->|"60s / 300s"| Broker
    Worker --> PG
    Worker --> Qdrant
    Worker --> Storage
    API --> Gemini["Gemini 2.5 Flash + gemini-embedding-001"]
    API -->|"fallback on error"| Groq["Groq Llama 3.3 70B"]
```

### Architectural Principles
- **Defense-in-Depth Multi-Tenancy:** Every document, version, extraction, chunk, job, and audit entry is scoped to an `organization_id`. Active membership in PostgreSQL (`users`, `organizations`, `organization_memberships`) is verified on every tenant request before Qdrant, PostgreSQL FTS, Redis cache, or LLM calls run.
- **Pre-Filtered Authorization:** Qdrant queries and PostgreSQL BM25 candidate queries filter strictly by `organization_id`, `document_status="active"`, allowed `publication_status`, and authorized `allowed_document_ids`.
- **Dual-Store Source of Truth:** Original binaries live in content-verified atomic object storage (`LocalStorageBackend`); extracted text (`document_extractions`) and chunks (`document_chunks`) live in PostgreSQL; dense embeddings (`1536` dimensions, cosine distance) live in Qdrant (`document_chunks` collection) tracked via `qdrant_synced_at`.

---

## 2. Configuration & Security Core

Modules: `app/core/config.py`, `app/core/security.py`, `app/core/middleware.py`.

### Environment & Startup Validation (`Settings`)
- Loaded via `pydantic-settings` (`BaseSettings`) with `.env` support and cached via `@lru_cache` (`get_settings()`).
- **CORS Origin Parsing:** Uses `pydantic_settings.NoDecode` + `_parse_cors_origins` to accept either comma-separated origins (`https://app.example.com,https://admin.example.com`) or JSON arrays.
- **Production Fail-Fast Validation:** When `APP_ENV` is `production` or `staging`:
  - Startup fails with `ValidationError` if `JWT_SECRET_KEY` is a default dev/placeholder string or shorter than `32` characters.
  - Interactive Swagger/OpenAPI endpoints (`/docs`, `/redoc`, `/openapi.json`) default to disabled (`is_docs_enabled == False`) unless `DOCS_ENABLED=true`.

### Cryptography & Authentication Tokens (`app/core/security.py`)
- **Password Hashing:** Argon2id via `pwdlib.PasswordHash.recommended()`.
- **JWT Structure (`PyJWT`):** HS256 (configurable) signed tokens carrying `sub` (user UUID), `token_type` (`access` or `refresh`), `jti`, `iat`, `exp`, and `is_platform_admin`.
- **Token Type Isolation:** `decode_token(..., expected_type=...)` strictly separates 15-minute access tokens from 7-day refresh tokens and rejects missing claims or weak algorithms.

### Baseline HTTP Security Headers (`app/core/middleware.py`)
`SecurityHeadersMiddleware` (pure ASGI) injects on all HTTP responses:
- `X-Content-Type-Options: nosniff`
- `X-Frame-Options: DENY`
- `Referrer-Policy: strict-origin-when-cross-origin`
- `Permissions-Policy: geolocation=(), microphone=(), camera=()`

---

## 3. PostgreSQL Data Model & Migrations

Modules: `app/database/postgres.py`, `app/database/base.py`, `app/database/models/*`, `app/database/migrations/*`.

| Table | Purpose | Key Constraints & Indexes |
|---|---|---|
| `users` | Platform identity records | Unique indexed `email`, `is_active`, `is_platform_admin` |
| `organizations` | Tenant workspaces | Unique indexed `slug`, `status IN ('active','suspended','deleted')` |
| `organization_memberships` | User-to-tenant roles | Unique `(organization_id, user_id)`, `role IN ('owner','admin','knowledge_manager','employee')` |
| `documents` | Logical document containers | `status IN ('active','archived','deleted')`, `visibility IN ('organization','restricted')` |
| `document_versions` | Versioned files & lifecycle | Unique `(document_id, version_number)`, DB check forcing completed processing before non-draft status, partial unique index enforcing max 1 `'published'` version per document |
| `document_extractions` | Extracted text & page arrays | 1:1 `unique` `document_version_id`, JSONB `pages` and `extractor_metadata` |
| `document_chunks` | Persisted chunks & sync audit | Unique `(document_version_id, chunk_index)`, `qdrant_synced_at`, `content_hash`, JSONB `chunk_metadata` |
| `document_permissions` | Restricted ACL grants | XOR check (`user_id` vs `role`), two partial unique indexes (`WHERE user_id IS NOT NULL` and `WHERE role IS NOT NULL`) |
| `ingestion_jobs` | Async ingestion queue state | `status IN ('queued','processing','completed','failed')`, `attempts >= 0` |
| `audit_logs` | Immutable security & ops trail | `outcome IN ('success','denied','failure')`, indexed `organization_id`, `actor_user_id`, `action`, `created_at` |

Database schema migrations are managed by **Alembic** (`app/database/migrations/env.py`) importing all models into `Base.metadata` and enforcing `alembic check` in CI. `SessionLocal` sets `expire_on_commit=False`, and auth dependencies detach read-only entities (`session.expunge(...)`) inside their commit boundary so downstream write routes never inherit implicit SQLAlchemy `autobegin` transactions.

---

## 4. Authentication, Multi-Tenant RBAC, ACLs & Rate Limiting

Modules: `app/auth/service.py`, `app/auth/permissions.py`, `app/auth/rate_limiter.py`, `app/auth/audit.py`.

- **Role Hierarchy:**
  - `owner` / `admin` (`ORG_ADMIN_ROLES`): Full organization management, membership administration, unrestricted access to all active documents within that tenant.
  - `knowledge_manager` (`KNOWLEDGE_MANAGEMENT_ROLES`): Document creation, version uploads, publication transitions, and ACL administration.
  - `employee`: Read access to `organization`-visible documents plus `restricted` documents explicitly granted to their `user_id` or `role`.
- **Tenant & ACL Resolution:**
  - `resolve_org_membership` joins `OrganizationMembership`, `User`, and `Organization` confirming all three are active.
  - `resolve_allowed_document_ids` computes active authorized document IDs in PostgreSQL before any retrieval executes.
  - `grant_document_permission` blocks cross-tenant sharing by verifying the target `user_id` holds an active membership in the document's `organization_id`.
- **Atomic Redis Rate Limiting:** `RedisRateLimiter` runs a single atomic Lua script (`INCR` + conditional `EXPIRE` on first count + `TTL`) scoped by `ratelimit:org:{org_id}:user:{user_id}:{scope}`. Exceeding the quota writes a `"security.rate_limit_exceeded"` audit log and returns HTTP `429` with `Retry-After`. Fails open on `RedisError` so transient cache issues never block authorized traffic.

---

## 5. Document Ingestion, Chunking & Indexing Pipeline

Modules: `app/ingestion/`.

### 1. Streaming File Validation (`validation.py`)
- Accepts `.pdf`, `.docx`, `.txt` up to `25 MB` (`MAX_FILE_SIZE_BYTES = 26,214,400`), streaming in `1 MB` chunks while computing SHA-256 (`content_hash`).
- Enforces file signatures beyond extensions: `%PDF-` magic header within first `1024` bytes for PDFs; valid ZIP integrity (`testzip() is None`) containing `[Content_Types].xml` and `word/document.xml` for DOCX; strict streaming UTF-8 decoding for TXT.

### 2. Atomic Storage & Transaction Hygiene (`storage_backends/local.py`, `pipeline.py`)
- Files are written to `organizations/{org_id}/documents/{doc_id}/versions/{version_id}/original{ext}` via temporary file + `os.fsync()` + atomic `os.link()`.
- If creating `DocumentVersion` + `IngestionJob` in PostgreSQL fails after storing the file, `_cleanup_orphaned_storage` removes the stored artifact automatically.

### 3. Extraction & Cleaning (`extractors/`, `cleaning.py`)
- **PDF (`pymupdf`):** Extracts per-page text preserving page numbers; rejects password-protected (`EncryptedPDFError`) and 0-page (`EmptyPDFError`) PDFs.
- **DOCX (`python-docx`):** Preserves paragraph/table body order, normalizes headings to `## Heading`, and serializes tables inside `[TABLE]...[/TABLE]` blocks.
- **TXT:** Decodes `utf-8-sig` (stripping BOM).
- **Text Cleaning:** Applies Unicode `NFC` normalization, normalizes newlines, removes control chars, and collapses 3+ blank lines.

### 4. Chunking Strategies (`app/ingestion/chunking/`)
Backed by `TiktokenCounter` (or `WhitespaceTokenCounter` in offline benchmarks) with configurable `chunk_size_tokens=500` and `chunk_overlap_tokens=50`:
- **`section_aware` (default):** Splits along Markdown headings, attaches `section_title` metadata, keeps `[TABLE]...[/TABLE]` blocks intact, and skips trailing token-tail overlap immediately after table units.
- **`fixed`:** Paragraph-aware sliding window packing without section grouping.
- **`semantic`:** Splits into sentences (`(?<=[.!?])\s+`), embeds units in one batch, and cuts chunks when token limits are exceeded or cosine similarity between adjacent units drops below `0.75` (once `>= 50` `min_tokens`).

Chunk IDs are deterministic `uuid5(namespace, f"{document_version_id}:{chunk_index}:{content_hash}")` for idempotent Qdrant upserts.

### 5. Embeddings & Qdrant Indexing (`embeddings/gemini.py`, `vector_store.py`, `indexing.py`)
- **Gemini MRL Embeddings:** Calls `gemini-embedding-001` (`output_dimensionality=1536`, batch size `50`) using `RETRIEVAL_DOCUMENT` (with document title) for indexing and `RETRIEVAL_QUERY` for search/Q&A, applying unit L2 normalization whenever `dimensions < 3072`.
- **Qdrant Collection:** Configured for `1536`-dim Cosine similarity with 7 `KEYWORD` payload indexes (`organization_id`, `document_id`, `document_version_id`, `publication_status`, `document_status`, `file_type`, `section_title`) and batched `wait=True` upserts (`batch_size=64`).

---

## 6. Temporal Document Publication Lifecycle

Modules: `app/services/document_publication_service.py`, `app/services/document_version_service.py`.

```mermaid
stateDiagram-v2
    [*] --> draft: Upload & Extract (processing=completed)
    draft --> published: Publish (supersedes prior published)
    draft --> scheduled: Schedule (effective_from > now)
    scheduled --> published: Beat Activation (effective_from <= now)
    published --> superseded: Newer version published/activated
    draft --> withdrawn: Withdraw
    scheduled --> withdrawn: Withdraw
    published --> withdrawn: Withdraw (caps effective_to = now)
```

- Every lifecycle operation acquires `SELECT ... FOR UPDATE` on `Document` before `DocumentVersion` to prevent deadlocks and concurrent version races.
- Effective intervals are half-open `[effective_from, effective_to)`, rejecting overlaps against scheduled or superseded versions.
- Publication, withdrawal, and document status changes update Qdrant chunk payloads in-place (`set_payload`) without re-embedding and invalidate the tenant's Redis query cache.

---

## 7. Hybrid Retrieval, Reranking & Context Assembly

Modules: `app/retrieval/`.

1. **Authorization & Filter Intersection (`filters.py`):** Intersects user-supplied `document_ids` with DB-verified `allowed_document_ids` (`resolve_effective_document_ids`); short-circuits immediately to `[]` if empty.
2. **Dense Retrieval (`dense.py`):** Queries Qdrant with mandatory `organization_id`, `document_status="active"`, and `publication_status` filters. Over-fetches `max(top_k * 3, 20)` when `as_of` point-in-time filtering is active.
3. **Sparse BM25 (`sparse.py`):** Queries authorized chunks from Postgres and scores using Okapi BM25 (`k1=1.5`, `b=0.75`).
4. **Reciprocal Rank Fusion (`hybrid.py`):** Combines top-20 dense and sparse legs cleanly using `rrf_k=60`:
   $$\text{RRF}(c) = \frac{1}{60 + \text{rank}_{\text{dense}}(c)} + \frac{1}{60 + \text{rank}_{\text{sparse}}(c)}$$
5. **Cross-Encoder Reranking (`reranker.py`):** `FlashRankReranker` scores `(query, chunk)` pairs using local ONNX `ms-marco-MiniLM-L-12-v2` (`max_length=512`).
6. **Context Builder Guardrails (`context_builder.py`):**
   - Refuses early if `max(score) < 0.15` (`min_top_score`).
   - Drops chunks `< 0.05` (`min_chunk_score`), exact `content_hash` duplicates, same-version overlaps with Jaccard $\ge 0.75$, excess chunks beyond `3` per document, and content exceeding `3000` tokens (`max_context_tokens`).

---

## 8. Grounded Answer Generation & Citation Verification

Modules: `app/generation/`.

- **Provider Resilience (`llm.py`):** `FallbackLLMClient` calls `GeminiLLMClient` (`gemini-2.5-flash`) with exponential retry backoff (`429`, `5xx`, network timeouts) and automatically falls back to `GroqLLMClient` (`llama-3.3-70b-versatile`) on any `LLMError`, tagging `used_fallback=True`.
- **Citation Verification (`citations.py`, `answer_service.py`):**
  - Parses inline `[1]` and `[1, 2]` citations against `available_citations`.
  - Rejects out-of-range hallucinated markers or uncited non-refusal outputs.
  - Performs up to one corrective LLM retry instructing exact citation markers; fails closed to canonical `NO_ANSWER_TEXT` (`status="citation_validation_failed"`) if still invalid.

---

## 9. Tenant- & ACL-Isolated Redis Query Cache

Modules: `app/cache/query_cache.py`.

- **Key Schema:** `rag:qa:org:{organization_id}:epoch:{epoch}:acl:{acl_hash}:{query_hash}`
  - `acl_hash`: 16-char SHA-256 of sorted `allowed_document_ids` (`["*"]` if unfiltered).
  - `query_hash`: 24-char SHA-256 of normalized query, filters, `top_k`, and conversation `history`.
- **O(1) Invalidations:** Document status updates, publishes, withdrawals, permission grants/revocations, and Celery Beat scheduled activations increment `rag:epoch:org:{organization_id}` via a single Redis `INCR`, immediately invalidating stale tenant answers without `KEYS`/`SCAN`.
- **Fail-Open Behavior:** Redis connectivity errors log warnings and treat reads as cache misses without interrupting `/ask`.

---

## 10. Celery Background Workers & Automated Recovery

Modules: `app/workers/celery_app.py`, `app/workers/tasks.py`.

- **Worker Guarantees:** `task_acks_late=True`, `worker_prefetch_multiplier=1`, `task_reject_on_worker_lost=True`, and `worker_hijack_root_logger=False`.
- **Failure Classification:** `process_ingestion_job_task` (`max_retries=3`) skips retries on permanent document errors (`CorruptPDFError`, `EncryptedPDFError`, `EmptyPDFError`, `CorruptDOCXError`, `InvalidTXTEncodingError`, `UnsupportedDocumentTypeError`), retries transient infrastructure failures with exponential countdown (`min(60, 5 * 2**retries)`), and writes `"ingestion.job_dead_letter"` audit logs on terminal failures.
- **Celery Beat Tasks:**
  - `activate_scheduled_versions_task` (every `60s`): activates due `scheduled` versions, syncs Qdrant payloads, and invalidates tenant cache.
  - `recover_stale_ingestion_jobs_task` (every `300s`): marks `processing` jobs older than `STALE_INGESTION_TIMEOUT_SECONDS` (`600s`) back to retryable `failed` and writes `"ingestion.job_recovered_stale"` audit entries.

---

## 11. FastAPI API Reference & Web Console

Modules: `app/main.py`, `app/api/dependencies.py`, `app/api/schemas.py`, `app/api/routes/*`, `app/ui/static/*`.

### Route Map
- **Health & Telemetry:** `GET /health/live`, `GET /health/ready`, `GET /metrics`
- **Web Console:** `GET /ui`, `/ui/static/*` (no-build editorial light SPA covering auth, tenant switching, `/ask` multi-turn Q&A with a live multi-stage thinking indicator/elapsed timer, citation skeleton loaders, Enter-to-send, `/search`, document upload + job polling, publish/withdraw, role ACLs, and admin stats/audit panels)
- **Auth:** `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `GET /auth/me`
- **Organizations:** `POST /organizations`, `GET /organizations`, `POST /organizations/{org_id}/memberships`
- **Documents & Jobs:** `POST /documents`, `GET /documents`, `GET /documents/{document_id}`, `PATCH /documents/{document_id}/status`, `POST /documents/{document_id}/versions` (`?async_ingest=true|false` returning `202` vs `201`), `GET /documents/{document_id}/versions`, `GET /documents/jobs/{job_id}`, `POST /documents/versions/{version_id}/publish`, `POST /documents/versions/{version_id}/schedule`, `POST /documents/versions/{version_id}/withdraw`, `POST /documents/{document_id}/permissions`, `DELETE /documents/{document_id}/permissions`
- **Search & Q&A:** `POST /search`, `POST /ask`
- **Platform Admin:** `GET /admin/stats`, `GET /admin/jobs`, `GET /admin/audit-logs`

---

## 12. Observability, Telemetry & Structured Logging

Modules: `app/observability/logging.py`, `app/observability/metrics.py`, `app/observability/middleware.py`.

- **Correlation & JSON Logs:** `ObservabilityMiddleware` validates or generates `X-Request-ID`, binds `contextvars` (`request_id`, `organization_id`, `user_id`, `task_id`), emits single-line JSON logs via `JsonLogFormatter` with automatic `[REDACTED]` masking for secret keys, and catches unhandled exceptions into a structured HTTP `500` JSON body.
- **Prometheus Metrics (`/metrics`):**
  - `ekp_http_requests_total`, `ekp_http_request_duration_seconds` (bounded to FastAPI route templates)
  - `ekp_qa_requests_total`, `ekp_qa_tokens_total`, `ekp_qa_duration_seconds`
  - `ekp_search_requests_total`, `ekp_search_duration_seconds`
  - `ekp_ingestion_jobs_total`, `ekp_ingestion_job_duration_seconds`, `ekp_scheduled_activations_total`

---

## 13. Evaluation Harness & Baseline Results

Modules: `evaluation/`.

Measured via `evaluation/benchmarks/runner.py` on the `1.0` benchmark dataset (**36 documents**, **39 versions**, **72 questions** across factual, exact keyword, multi-document, semantic, conflicting/outdated, permission-restricted, version-sensitive, and unanswerable categories):

| Retriever (K=5) | Recall@5 | Precision@5 | MRR | NDCG@5 | Leaks | Avg ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 0.9464 | 0.2464 | 0.8259 | 0.8533 | 0 | 2.03 | 2.63 |
| `sparse_bm25` | 0.9286 | 0.2393 | 0.9196 | 0.9118 | 0 | 2.02 | 2.58 |
| `hybrid_rrf` | 0.9821 | 0.2536 | 0.9366 | 0.9442 | 0 | 5.15 | 6.68 |
| `hybrid_flashrank` | **1.0000** | **0.2571** | **0.9911** | **0.9912** | **0** | 70.40 | 83.64 |

- **Generation & Grounding:** Mean faithfulness `0.8833`, answer relevance `0.8704`, citation correctness `0.8704`, context relevance `0.8025`, no-answer accuracy `0.9375`.
- **Security Invariants:** `0` cross-tenant leaks, `0` unauthorized ACL leaks, `0` withdrawn/draft/deleted leaks, `0` unauthorized citations, dynamic ACL revocation verified `True`.

---

## 14. Docker Deployment, CI/CD & Production Operations

Files: `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `.github/workflows/ci.yml`, `.github/workflows/pages.yml`.

- **Multi-Stage Production Image:** Built with `python:3.12-slim-bookworm` + `uv sync --frozen --no-dev --no-install-project`, running as non-root `appuser` (`uid: 10001`).
- **Docker Compose Topology:**
  - `postgres` (`16.16-alpine3.24`), `qdrant` (`v1.20.2`), `redis` (`8.10.3-alpine`)
  - `migrate` (`alembic upgrade head` gated on `postgres` health)
  - `api` (port `8000`, `/health/ready` healthcheck, mounts `app_storage:/app/storage` and `flashrank_cache:/tmp/flashrank`)
  - `worker` (Celery concurrency `2`, mounts shared `app_storage` and `flashrank_cache`)
  - `beat` (Celery Beat schedule at `/tmp/celerybeat-schedule`)
- **CI Workflows:**
  - `ci.yml`: Ruff lint + unit tests (`lint-and-unit`), full Postgres/Redis/Qdrant integration tests + `alembic upgrade head && alembic check` (`integration-and-migrations`), and Docker image build verification (`docker-build`).
  - `pages.yml`: Deploys `docs/` automatically to GitHub Pages.
