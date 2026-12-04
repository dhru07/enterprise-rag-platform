# Enterprise Knowledge Intelligence Platform

[![CI](https://github.com/dhru07/enterprise-rag-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/dhru07/enterprise-rag-platform/actions/workflows/ci.yml)
[![Deploy Documentation to GitHub Pages](https://github.com/dhru07/enterprise-rag-platform/actions/workflows/pages.yml/badge.svg)](https://github.com/dhru07/enterprise-rag-platform/actions/workflows/pages.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

A multi-tenant enterprise RAG platform providing **permission-aware document ingestion, versioned publication lifecycle management, hybrid search, and grounded citation-backed Q&A**.

Built as a clean modular monolith with **FastAPI**, **PostgreSQL**, **Qdrant**, **Redis**, **Celery**, **Google Gemini**, **Groq** fallback, **FlashRank ONNX reranking**, Prometheus observability, and an integrated **Web Console** (`/ui`).

- **Live Documentation Portal (GitHub Pages):** https://dhru07.github.io/enterprise-rag-platform/ ([`docs/index.html`](docs/index.html))
- **Full Technical Documentation:** [`docs/FULL_DOCUMENTATION.md`](docs/FULL_DOCUMENTATION.md)
- **Demo Video:** [`docs/assets/demo.mp4`](docs/assets/demo.mp4)

## Demo Walkthrough

![Enterprise Knowledge Intelligence Platform Demo](docs/assets/demo.gif)

*End-to-end walkthrough of user registration, tenant creation, document ingestion, publication lifecycle, FlashRank-reranked Q&A with inline `[1]` citations, and hybrid search ([download full-res MP4](docs/assets/demo.mp4)).*

---

## Architecture

```mermaid
flowchart LR
    User["User / Browser (/ui)"] --> API["FastAPI API (ekp-api:8000)"]
    API --> PG["PostgreSQL 16 (Tenants, Docs, Chunks, ACLs, Audit Logs)"]
    API --> Redis["Redis 8 (Rate Limits, Query Cache Epochs, Celery Broker)"]
    API --> Qdrant["Qdrant (Dense Vectors: 1536-dim)"]
    API -->|"async_ingest=true"| Worker["Celery Worker (ekp-worker)"]
    Beat["Celery Beat (ekp-beat)"] -->|"60s schedule / 300s recovery"| Redis
    Worker --> PG
    Worker --> Qdrant
    Worker --> Storage["Shared Storage Volume (/app/storage)"]
    API --> Storage
    API --> LLM["Gemini 2.5 Flash -> Groq Llama 3.3 70B"]
```

### Core Guarantees
- **Strict Tenant & ACL Isolation:** Every search and Q&A request resolves `OrganizationMembership` and `DocumentPermission` grants before querying Qdrant or PostgreSQL FTS. Cached Q&A responses in Redis include tenant ID, O(1) tenant epoch, and canonical ACL hash in the cache key.
- **Versioned Knowledge Lifecycle:** Supports `draft` → `scheduled` → `published` → `superseded` / `withdrawn` states, temporal `effective_from` / `effective_to` intervals, and historical `?as_of` retrieval.
- **Hybrid Retrieval + Reranking:** Combines dense vector search (`gemini-embedding-001`, 1536 dims) with PostgreSQL full-text BM25 via Reciprocal Rank Fusion (RRF), followed by local ONNX cross-encoder reranking (`FlashRank` `ms-marco-MiniLM-L-12-v2`).
- **Grounded Generation & Refusal Gates:** Low-confidence contexts are refused cleanly via `min_rerank_top_score` before LLM invocation; answers enforce inline `[N]` citations and fall back from Gemini to Groq (`llama-3.3-70b-versatile`) on transient provider errors.

---

## Quickstart

### 1. Run Full Stack with Docker Compose (Recommended)

1. Copy `.env.example` to `.env` and configure `GEMINI_API_KEY`, optional `GROQ_API_KEY`, and a strong `JWT_SECRET_KEY`:
   ```bash
   cp .env.example .env
   python3 -c "import secrets; print(secrets.token_urlsafe(48))"
   ```
2. Build and start infrastructure, schema migrations (`ekp-migrate`), API (`ekp-api`), Celery worker (`ekp-worker`), and Celery beat (`ekp-beat`):
   ```bash
   docker compose up -d --build
   # If you edit .env after containers exist, recreate app containers to apply new keys:
   docker compose up -d --force-recreate api worker beat
   ```
3. Verify readiness, inspect logs, and open the Web Console:
   - **Web Console UI:** http://localhost:8000/ui *(register/sign in → create org → upload `.pdf`/`.docx`/`.txt` → click **Publish** → ask grounded questions in **Ask & Search**)*
   - **Interactive API Docs (Swagger, dev):** http://localhost:8000/docs
   - **Readiness Check:** `curl http://localhost:8000/health/ready`
   - **Prometheus Metrics:** http://localhost:8000/metrics
   - **Follow API & Worker Logs:** `docker compose logs -f api worker`

### 2. Local Development Setup

```bash
# Start PostgreSQL (port 5433), Qdrant (6333), and Redis (6379)
docker compose up -d postgres qdrant redis

# Install dependencies and apply database migrations
uv sync --frozen
uv run alembic upgrade head

# Start API, Worker, and Beat in separate terminals
uv run uvicorn app.main:app --reload
uv run celery -A app.workers.celery_app worker --loglevel=info
uv run celery -A app.workers.celery_app beat --loglevel=info --schedule=/tmp/celerybeat-schedule
```

---

## API & RBAC Surface

### Organization Roles
- `owner` / `admin`: Organization creation, membership management, document/ACL management, knowledge consumption.
- `knowledge_manager`: Document creation, version uploads, publishing, scheduling, withdrawal, and ACL grants.
- `employee`: Read access to organization-wide documents and explicitly granted `restricted` documents.

### Primary Endpoints
| Domain | Endpoints |
|---|---|
| **Auth** | `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `GET /auth/me` |
| **Tenants** | `POST /organizations`, `GET /organizations`, `POST /organizations/{org_id}/memberships` |
| **Documents** | `POST /documents`, `GET /documents`, `GET /documents/{doc_id}`, `PATCH /documents/{doc_id}/status` |
| **Versions & Jobs** | `POST /documents/{doc_id}/versions`, `GET /documents/{doc_id}/versions`, `GET /documents/jobs/{job_id}`, `POST /documents/versions/{version_id}/publish`, `POST /documents/versions/{version_id}/schedule`, `POST /documents/versions/{version_id}/withdraw` |
| **ACLs** | `POST /documents/{doc_id}/permissions`, `DELETE /documents/{doc_id}/permissions` |
| **Search & Q&A** | `POST /search`, `POST /ask` |
| **Admin** | `GET /admin/stats`, `GET /admin/jobs`, `GET /admin/audit-logs` |
| **Operations** | `GET /health/live`, `GET /health/ready`, `GET /metrics`, `GET /ui` |

---

## Baseline Evaluation Summary

Measured by `evaluation/benchmarks/runner.py` across **36 documents** (**39 versions**, **72 evaluation questions**) in deterministic benchmark mode (`evaluation/reports/baseline_report.md`):

| Retriever (K=5) | Recall@5 | Precision@5 | MRR | NDCG@5 | Leaks | Avg ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 0.9464 | 0.2464 | 0.8259 | 0.8533 | 0 | 2.03 | 2.63 |
| `sparse_bm25` | 0.9286 | 0.2393 | 0.9196 | 0.9118 | 0 | 2.02 | 2.58 |
| `hybrid_rrf` | 0.9821 | 0.2536 | 0.9366 | 0.9442 | 0 | 5.15 | 6.68 |
| `hybrid_flashrank` | **1.0000** | **0.2571** | **0.9911** | **0.9912** | **0** | 70.40 | 83.64 |

- **Mean faithfulness:** `0.8833` | **No-answer accuracy:** `0.9375`
- **Security invariants:** `0` cross-tenant, unauthorized ACL, withdrawn, draft, or deleted leaks; `0` unauthorized citations.

---

## Testing & CI

```bash
# Lint
uv run ruff check .

# Full test suite (requires Postgres test DB, Qdrant, and Redis)
uv run pytest -v

# Check Alembic migration state
uv run alembic check
```

GitHub Actions (`.github/workflows/ci.yml`) runs Ruff lint, unit tests, full Postgres/Redis/Qdrant integration tests, `alembic upgrade head && alembic check`, and a Docker production image smoke test on pushes and pull requests to `main`. `.github/workflows/pages.yml` deploys [`docs/`](docs/) to GitHub Pages when documentation changes land on `main` (enable **Settings → Pages → Source: GitHub Actions** once pushed).

---

## Operations & Recovery Runbook

### Configuration & Production Hardening
- Setting `APP_ENV=production` or `APP_ENV=staging`:
  - **Requires** a non-default `JWT_SECRET_KEY` of at least `32` characters (startup fails fast otherwise).
  - **Disables** `/docs`, `/redoc`, and `/openapi.json` by default unless `DOCS_ENABLED=true`.
  - Use `CORS_ALLOWED_ORIGINS` (comma-separated or JSON array) to restrict cross-origin browser access.
- Both `api` and `worker` containers **must** mount the same `app_storage` volume at `STORAGE_ROOT_PATH` (`/app/storage`) so files written during upload are readable by async Celery workers.

### Background Tasks & Failure Recovery
- **Retry & Dead-Letter Handling:** `process_ingestion_job_task` skips retries on permanent document errors (`CorruptPDFError`, `EncryptedPDFError`, `EmptyPDFError`, `CorruptDOCXError`, `InvalidTXTEncodingError`, `UnsupportedDocumentTypeError`) and retries transient errors with exponential backoff up to `max_retries=3`, recording `"ingestion.job_dead_letter"` in `audit_logs`.
- **Stuck Jobs (`processing` > `STALE_INGESTION_TIMEOUT_SECONDS`):** Celery Beat schedules `recover_stale_ingestion_jobs_task` every `300s` to transition stale jobs to `failed` and emit `"ingestion.job_recovered_stale"` audit entries so they can be re-triggered idempotently.
- **Scheduled Publications:** Celery Beat runs `activate_scheduled_versions_task` every `60s`, promoting due versions, syncing Qdrant payloads, and bumping the tenant's Redis cache epoch (`rag:epoch:org:{organization_id}`).
- **Redis Outages:** Both rate limiting and Q&A caching fail open on `RedisError`, allowing authenticated traffic and direct retrieval/LLM execution to continue without hard downtime.

### Observability
- Logs emit single-line JSON (`LOG_FORMAT=json`) with `request_id`, `organization_id`, `user_id`, and `task_id` correlation fields and `[REDACTED]` masking for secret-like keys.
- `X-Request-ID` is accepted (validated) or generated per HTTP request and returned in every response header.
- Scrape `/metrics` for `ekp_http_*`, `ekp_qa_*`, `ekp_search_*`, `ekp_ingestion_*`, and `ekp_scheduled_activations_total`.
